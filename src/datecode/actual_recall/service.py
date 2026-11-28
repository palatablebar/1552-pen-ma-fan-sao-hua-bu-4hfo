from hashlib import sha256

from ..camera_backlog import service as dispatch_service
from ..camera_backlog.contracts import Policy
from ..coder_verification.service import compact
from ..defect_stumps import service as model_service
from ..pipeline import compute_shift
from ..rescan_quality import service as calibration_service
from .contracts import (CALIBRATION_MINIMUM, EFFECT_LABELS, EXECUTION_STATES, FOLD_LABELS,
                        OrderRuling, RecallReport, RecomputeOutcome, WithdrawnActual)


def locate_fold(windows, key):
    for name, entries in windows.partitions():
        if any(record.key == key for record in entries):
            return name
    return None


def classify_withdrawals(windows, keys):
    excluded = dict(windows.excluded)
    withdrawn = []
    for key in keys:
        fold = locate_fold(windows, key)
        if fold == 'live':
            raise ValueError(f'{key} 属于当班单据，历史实绩撤回不包含当班')
        if fold is None:
            if key in excluded:
                raise ValueError(f'{key} 已在隔离中（{excluded[key]}），无可撤回的历史实绩')
            raise ValueError(f'{key} 不在本班历史实绩中')
        withdrawn.append(WithdrawnActual(key, fold))
    return tuple(withdrawn)


def validate_started(shift, started_keys):
    dispatched = {job.key for job in shift.allocation.jobs if job.state == '已分派'}
    known = {job.key for job in shift.allocation.jobs}
    for key in started_keys:
        if key not in known:
            raise ValueError(f'{key} 不在本班签单中，无法登记开工')
        if key not in dispatched:
            raise ValueError(f'{key} 的签发处置不是已分派，不能登记开工')
    return frozenset(started_keys)


def evaluation_snapshot(report):
    return {'status': report.status, 'count': report.count, 'mae': report.mae,
            'error': report.error, 'coverage': report.auxiliary}


def build_rulings(shift, started, *, ready, ready_basis='', ready_detail='',
                  blocked_basis='', blocked_detail='', triage=None):
    rulings = []
    for job in shift.allocation.jobs:
        if job.key in started:
            rulings.append(OrderRuling(job.key, job.state, True, True, 'KEPT_STARTED',
                                       f'已开工，保留原凭证 {shift.receipt.stamp} 与工位占用'))
            continue
        if job.state not in EXECUTION_STATES:
            rulings.append(OrderRuling(job.key, job.state, False, False, 'SIGNED_ASIDE',
                                       f'签发处置为{job.state}，不属于可开工签单'))
            continue
        if not ready:
            rulings.append(OrderRuling(job.key, job.state, False, False, blocked_basis, blocked_detail))
            continue
        if triage is not None:
            renewed = triage.get(job.key)
            if renewed != '候选':
                rulings.append(OrderRuling(job.key, job.state, False, False, 'DISPOSITION_CHANGED',
                                           f'重算后处置变为{renewed}，须重新签发后方可开工'))
                continue
        rulings.append(OrderRuling(job.key, job.state, False, True, ready_basis, ready_detail))
    return tuple(rulings)


def recompute_evaluation(shift, withdrawn, started):
    """回放实绩撤回：只重算评估，签单处置不受影响。"""
    dropped = {item.key for item in withdrawn}
    retrospective = tuple(point for point in shift.retrospective if point.key not in dropped)
    evaluated = calibration_service.validate_predictions(retrospective, shift.fitted_calibration)
    report = calibration_service.performance(evaluated)
    outcome = RecomputeOutcome(('evaluation',), True, None, evaluation_snapshot(report), None, None)
    rulings = build_rulings(shift, started, ready=True,
                            ready_basis='REPLAY_KEPT', ready_detail='撤回仅涉回放实绩，评估已重算，签发不受影响')
    return outcome, rulings


def recompute_calibration(shift, withdrawn, started):
    """校准实绩撤回：保留原预测，关联签单等待新校准齐备。"""
    dropped = {item.key for item in withdrawn}
    remaining = tuple(vector for vector in shift.features.calibration if vector.key not in dropped)
    if len(remaining) < CALIBRATION_MINIMUM:
        outcome = RecomputeOutcome(('calibration', 'evaluation'), False,
                                   f'校准实绩剩余 {len(remaining)} 条，不足 {CALIBRATION_MINIMUM} 条，等待新校准',
                                   None, None, None)
        rulings = build_rulings(shift, started, ready=False,
                                blocked_basis='AWAIT_CALIBRATION',
                                blocked_detail='校准实绩已撤回，原预测保留，关联签单等待新校准')
        return outcome, rulings
    predictions = model_service.predict(shift.kernel, remaining, shift.state.fingerprint)
    verification = calibration_service.prepare_verification(predictions)
    retrospective = tuple(point for point in shift.retrospective if point.key not in dropped)
    evaluated = calibration_service.validate_predictions(retrospective, verification)
    report = calibration_service.performance(evaluated)
    outcome = RecomputeOutcome(('calibration', 'evaluation'), True, None, evaluation_snapshot(report),
                               {'method': verification.method, 'size': verification.size}, None)
    rulings = build_rulings(shift, started, ready=True,
                            ready_basis='RECALIBRATED', ready_detail='原预测保留，配套校准已重算齐备，签单恢复执行')
    return outcome, rulings


def recompute_model(shift, withdrawn, started):
    """训练实绩撤回：缺陷预测与配套校准失效重算，齐备才恢复签发。"""
    dropped = {item.key for item in withdrawn}
    remaining_docs = [doc for doc in shift.documents if doc.get('key') not in dropped]
    try:
        fresh = compute_shift(remaining_docs, shift.capacity, shift.mode, as_of=shift.as_of)
    except (ValueError, ArithmeticError) as failure:
        outcome = RecomputeOutcome(('model', 'calibration', 'evaluation'), False, str(failure),
                                   None, None, None)
        rulings = build_rulings(shift, started, ready=False,
                                blocked_basis='AWAIT_REFIT',
                                blocked_detail='训练实绩已撤回，缺陷预测与配套校准失效，重算未齐备')
        return outcome, rulings
    policy = Policy.select(shift.capacity, shift.mode)
    attention = frozenset(fresh.drift.domain)
    triage = {}
    for assessment in fresh.checked_live:
        triage[assessment.raw.key] = dispatch_service.recommend(assessment, attention, policy).state
    outcome = RecomputeOutcome(('model', 'calibration', 'evaluation'), True, None,
                               evaluation_snapshot(fresh.performance),
                               {'method': fresh.fitted_calibration.method, 'size': fresh.fitted_calibration.size},
                               {'name': fresh.kernel.name, 'feature': fresh.kernel.feature})
    rulings = build_rulings(shift, started, ready=True,
                            ready_basis='REFIT_READY', ready_detail='缺陷预测与配套校准已重算齐备，恢复签发',
                            triage=triage)
    return outcome, rulings


def dedupe_keys(keys, label):
    if not isinstance(keys, (list, tuple)):
        raise ValueError(f'{label}单号须为数组')
    seen = []
    for key in keys:
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f'{label}单号须为非空字符串')
        key = key.strip()
        if key not in seen:
            seen.append(key)
    return tuple(seen)


def capacity_hold(shift, started):
    plan = shift.allocation
    occupied = sum(job.cost for job in plan.jobs if job.state == '已分派')
    hold = sum(job.cost for job in plan.jobs if job.key in started)
    return {'capacity': plan.capacity, 'occupied': occupied, 'balance': plan.balance,
            'started_hold': hold, 'recompute_hold': 0}


def recall_actuals(shift, withdraw_keys, started_keys=()):
    withdraw = dedupe_keys(withdraw_keys, '撤回')
    if not withdraw:
        raise ValueError('撤回实绩单号不能为空')
    started = dedupe_keys(started_keys, '开工')
    withdrawn = classify_withdrawals(shift.windows, withdraw)
    started_set = validate_started(shift, started)
    folds = {item.fold for item in withdrawn}
    if 'train' in folds:
        outcome, rulings = recompute_model(shift, withdrawn, started_set)
    elif 'calibration' in folds:
        outcome, rulings = recompute_calibration(shift, withdrawn, started_set)
    else:
        outcome, rulings = recompute_evaluation(shift, withdrawn, started_set)
    status = 'READY' if outcome.ready else 'PENDING_RECOMPUTE'
    trace = (shift.receipt.stamp, tuple(sorted(withdraw)), tuple(sorted(started)), status)
    recall_id = sha256(compact(trace).encode()).hexdigest()[4:20]
    summary = {'total': len(rulings),
               'executable': sum(1 for ruling in rulings if ruling.executable),
               'blocked': sum(1 for ruling in rulings
                              if not ruling.executable and ruling.basis != 'SIGNED_ASIDE'),
               'started': len(started_set), 'withdrawn': len(withdrawn)}
    return RecallReport(shift.receipt.stamp, recall_id, status, withdrawn, outcome, rulings,
                        capacity_hold(shift, started_set), summary)


def recall_dict(report):
    return {'run_id': report.run_id, 'recall_id': report.recall_id, 'status': report.status,
            'withdrawn': [{'key': item.key, 'fold': item.fold, 'label': FOLD_LABELS[item.fold]}
                          for item in report.withdrawn],
            'recompute': {'effects': [{'code': code, 'label': EFFECT_LABELS[code]}
                                      for code in report.recompute.effects],
                          'ready': report.recompute.ready, 'error': report.recompute.error,
                          'evaluation': report.recompute.evaluation,
                          'calibration': report.recompute.calibration,
                          'model': report.recompute.model},
            'capacity': dict(report.capacity),
            'orders': [{'key': ruling.key, 'state': ruling.state, 'started': ruling.started,
                        'executable': ruling.executable, 'basis': ruling.basis,
                        'detail': ruling.detail} for ruling in report.orders],
            'summary': dict(report.summary)}
