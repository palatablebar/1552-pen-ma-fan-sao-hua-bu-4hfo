import pytest

from datecode.entry import app
from datecode.pipeline import preview_shift
from datecode.rescan_quality import service as calibration_service
from datecode.actual_recall.contracts import CALIBRATION_MINIMUM
from datecode.actual_recall.service import recall_actuals, recall_dict

ROUTE = '/api/datecode'
EXECUTION_STATES = ('已分派', '候补')


@pytest.fixture(scope='module')
def shift():
    return preview_shift(12, 'balanced')


@pytest.fixture(scope='module')
def folds(shift):
    return {name: tuple(record.key for record in entries) for name, entries in shift.windows.partitions()}


def dispatched(shift):
    return [job.key for job in shift.allocation.jobs if job.state == '已分派']


def executable_keys(report):
    return {ruling.key for ruling in report.orders if ruling.executable}


def test_replay_withdrawal_only_recomputes_evaluation(shift, folds):
    report = recall_actuals(shift, folds['replay'][:2])
    assert report.status == 'READY'
    assert report.recompute.effects == ('evaluation',)
    assert report.recompute.calibration is None and report.recompute.model is None
    assert report.recompute.evaluation['count'] == len(folds['replay']) - 2
    expect = {job.key for job in shift.allocation.jobs if job.state in EXECUTION_STATES}
    assert executable_keys(report) == expect
    assert report.summary['blocked'] == 0
    assert all(ruling.basis == 'REPLAY_KEPT' for ruling in report.orders if ruling.key in expect)


def test_replay_withdrawal_evaluation_matches_direct_recompute(shift, folds):
    dropped = set(folds['replay'][:5])
    report = recall_actuals(shift, sorted(dropped))
    retrospective = tuple(point for point in shift.retrospective if point.key not in dropped)
    direct = calibration_service.performance(
        calibration_service.validate_predictions(retrospective, shift.fitted_calibration))
    assert report.recompute.evaluation['count'] == direct.count
    assert report.recompute.evaluation['mae'] == direct.mae


def test_replay_fully_withdrawn_keeps_shift_ready_with_undefined_metrics(shift, folds):
    report = recall_actuals(shift, folds['replay'])
    assert report.status == 'READY'
    assert report.recompute.evaluation['status'] == 'NO_MATURE_RESULT'
    assert report.recompute.evaluation['count'] == 0
    assert all(ruling.executable for ruling in report.orders if ruling.state in EXECUTION_STATES)


def test_calibration_withdrawal_keeps_predictions_and_recalibrates(shift, folds):
    report = recall_actuals(shift, folds['calibration'][:4])
    assert report.status == 'READY'
    assert report.recompute.effects == ('calibration', 'evaluation')
    assert report.recompute.model is None
    assert report.recompute.calibration['size'] == len(folds['calibration']) - 4
    assert {ruling.basis for ruling in report.orders if ruling.state in EXECUTION_STATES} == {'RECALIBRATED'}


def test_calibration_shortage_blocks_unsigned_orders_until_ready(shift, folds):
    leave = CALIBRATION_MINIMUM - 1
    withdraw = folds['calibration'][:len(folds['calibration']) - leave]
    started = dispatched(shift)[:1]
    report = recall_actuals(shift, withdraw, started)
    assert report.status == 'PENDING_RECOMPUTE'
    assert report.recompute.ready is False
    assert '等待新校准' in report.recompute.error
    blocked = {ruling.key for ruling in report.orders if ruling.basis == 'AWAIT_CALIBRATION'}
    expect = {job.key for job in shift.allocation.jobs if job.state in EXECUTION_STATES} - set(started)
    assert blocked == expect
    assert all(not ruling.executable for ruling in report.orders if ruling.key in blocked)


def test_training_withdrawal_recomputes_model_and_calibration(shift, folds):
    report = recall_actuals(shift, folds['train'][:3])
    assert report.status == 'READY'
    assert report.recompute.effects == ('model', 'calibration', 'evaluation')
    assert report.recompute.model is not None and report.recompute.calibration is not None
    for ruling in report.orders:
        if ruling.state in EXECUTION_STATES:
            assert ruling.basis in ('REFIT_READY', 'DISPOSITION_CHANGED')
            assert ruling.executable == (ruling.basis == 'REFIT_READY')


def test_training_withdrawal_can_change_disposition(shift, folds):
    top = sorted(shift.windows.train, key=lambda record: -record.outcome)[:40]
    report = recall_actuals(shift, tuple(record.key for record in top))
    assert report.status == 'READY'
    changed = {ruling.key for ruling in report.orders if ruling.basis == 'DISPOSITION_CHANGED'}
    assert changed == {'DC-1264'}
    assert all(not ruling.executable for ruling in report.orders if ruling.key in changed)


def test_training_withdrawal_beyond_minimum_waits_for_recompute(shift, folds):
    withdraw = folds['train'][:len(folds['train']) - 15]
    report = recall_actuals(shift, withdraw)
    assert report.status == 'PENDING_RECOMPUTE'
    assert report.recompute.error
    assert {ruling.basis for ruling in report.orders
            if ruling.state in EXECUTION_STATES} == {'AWAIT_REFIT'}


def test_started_orders_keep_receipt_and_occupancy(shift, folds):
    started = dispatched(shift)[:2]
    withdraw = folds['train'][:len(folds['train']) - 15]
    report = recall_actuals(shift, withdraw, started)
    kept = {ruling.key: ruling for ruling in report.orders if ruling.started}
    assert set(kept) == set(started)
    assert all(ruling.executable and ruling.basis == 'KEPT_STARTED' for ruling in kept.values())
    assert all(report.run_id in ruling.detail for ruling in kept.values())
    hold = sum(job.cost for job in shift.allocation.jobs if job.key in set(started))
    assert report.capacity['started_hold'] == hold
    assert report.capacity['occupied'] + report.capacity['balance'] == report.capacity['capacity']


def test_failed_recompute_retry_is_idempotent_and_holds_no_extra_station(shift, folds):
    withdraw = folds['train'][:len(folds['train']) - 15]
    started = dispatched(shift)[:1]
    first = recall_actuals(shift, withdraw, started)
    second = recall_actuals(shift, withdraw, started)
    assert first.status == second.status == 'PENDING_RECOMPUTE'
    assert first.recall_id == second.recall_id
    assert first.capacity == second.capacity
    assert first.capacity['recompute_hold'] == 0
    assert recall_dict(first) == recall_dict(second)


def test_capacity_conservation_holds_for_every_fold(shift, folds):
    for fold in ('replay', 'calibration', 'train'):
        report = recall_actuals(shift, folds[fold][:1])
        capacity = report.capacity
        assert capacity['occupied'] + capacity['balance'] == capacity['capacity']
        assert capacity['recompute_hold'] == 0
        assert 0 <= capacity['started_hold'] <= capacity['occupied']


def test_mixed_withdrawal_uses_strongest_effect(shift, folds):
    report = recall_actuals(shift, [folds['replay'][0], folds['calibration'][0]])
    assert report.recompute.effects == ('calibration', 'evaluation')
    report = recall_actuals(shift, [folds['replay'][0], folds['train'][0]])
    assert report.recompute.effects == ('model', 'calibration', 'evaluation')


def test_duplicate_withdrawal_keys_are_deduplicated(shift, folds):
    single = recall_actuals(shift, folds['replay'][:1])
    double = recall_actuals(shift, [folds['replay'][0], folds['replay'][0]])
    assert len(double.withdrawn) == 1
    assert single.recall_id == double.recall_id


def test_live_or_isolated_or_unknown_keys_cannot_be_withdrawn(shift, folds):
    with pytest.raises(ValueError, match='当班'):
        recall_actuals(shift, folds['live'][:1])
    isolated = shift.windows.excluded[0][0]
    with pytest.raises(ValueError, match='隔离'):
        recall_actuals(shift, [isolated])
    with pytest.raises(ValueError, match='不在本班历史实绩'):
        recall_actuals(shift, ['DC-0000'])


def test_started_must_be_dispatched_orders(shift, folds):
    waiting = next(job.key for job in shift.allocation.jobs if job.state != '已分派')
    with pytest.raises(ValueError, match='不能登记开工'):
        recall_actuals(shift, folds['replay'][:1], [waiting])
    with pytest.raises(ValueError, match='不在本班签单'):
        recall_actuals(shift, folds['replay'][:1], ['DC-0000'])


def test_recall_endpoint_reports_executability_and_basis():
    client = app.test_client()
    response = client.post(ROUTE + '/recall', json={'withdraw': ['DC-1221']})
    assert response.status_code == 200
    report = response.get_json()
    assert report['status'] == 'READY'
    assert report['run_id'] and report['recall_id']
    assert all(set(order) == {'key', 'state', 'started', 'executable', 'basis', 'detail'}
               for order in report['orders'])
    assert any(order['executable'] for order in report['orders'])
    assert all(order['detail'] for order in report['orders'])


def test_recall_endpoint_started_orders_stay_executable():
    client = app.test_client()
    response = client.post(ROUTE + '/recall', json={
        'withdraw': ['DC-1185', 'DC-1186', 'DC-1187'], 'started': ['DC-1264']})
    assert response.status_code == 200
    report = response.get_json()
    started = {order['key']: order for order in report['orders'] if order['started']}
    assert set(started) == {'DC-1264'}
    assert started['DC-1264']['executable'] is True
    assert started['DC-1264']['basis'] == 'KEPT_STARTED'
    assert report['capacity']['started_hold'] > 0


def test_recall_endpoint_rejects_bad_requests():
    client = app.test_client()
    assert client.post(ROUTE + '/recall', json={'started': []}).status_code == 422
    assert client.post(ROUTE + '/recall', json={'withdraw': []}).status_code == 422
    assert client.post(ROUTE + '/recall', json={'withdraw': ['DC-1253']}).status_code == 422
    assert client.post(ROUTE + '/recall', json={'withdraw': ['DC-1221'], 'capacity': 0}).status_code == 422
    assert client.post(ROUTE + '/recall', json={'withdraw': ['DC-1221'], 'as_of': 96}).status_code == 422
    assert client.post(ROUTE + '/recall', json={'withdraw': ['DC-1221'], 'extra': 1}).status_code == 422
