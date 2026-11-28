from dataclasses import dataclass

FOLD_LABELS = {'train': '训练实绩', 'calibration': '校准实绩', 'replay': '回放实绩'}
EFFECT_LABELS = {'model': '缺陷预测', 'calibration': '配套校准', 'evaluation': '回放评估'}
CALIBRATION_MINIMUM = 3
EXECUTION_STATES = ('已分派', '候补')


@dataclass(frozen=True, slots=True)
class WithdrawnActual:
    key: str
    fold: str


@dataclass(frozen=True, slots=True)
class OrderRuling:
    key: str
    state: str
    started: bool
    executable: bool
    basis: str
    detail: str


@dataclass(frozen=True, slots=True)
class RecomputeOutcome:
    effects: tuple[str, ...]
    ready: bool
    error: str | None
    evaluation: dict | None
    calibration: dict | None
    model: dict | None


@dataclass(frozen=True, slots=True)
class RecallReport:
    run_id: str
    recall_id: str
    status: str
    withdrawn: tuple[WithdrawnActual, ...]
    recompute: RecomputeOutcome
    orders: tuple[OrderRuling, ...]
    capacity: dict
    summary: dict
