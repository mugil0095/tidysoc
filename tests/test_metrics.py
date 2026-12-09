import numpy as np
import pytest

from triagecrew.data.columns import BP, FP, LABELS, TP
from triagecrew.model.metrics import evaluate


def _onehot(preds):
    return np.array([[1.0 if c == p else 0.0 for c in LABELS] for p in preds])


def test_perfect_predictions():
    y = np.array([TP, BP, FP, TP])
    m = evaluate(y, _onehot(y), list(LABELS))
    assert m["macro_f1"] == 1.0
    assert m["tp_missed_rate"] == 0.0
    assert m["coverage_at_90_precision"] == 1.0
    assert m["confusion"] == [[2, 0, 0], [0, 1, 0], [0, 0, 1]]


def test_tp_missed_rate():
    y = np.array([TP, TP, TP, TP, BP])
    pred = [TP, TP, TP, FP, BP]
    assert evaluate(y, _onehot(pred), list(LABELS))["tp_missed_rate"] == pytest.approx(0.25)


def test_coverage_zero_when_precision_never_reaches_90():
    y = np.array([TP, BP, FP])
    assert evaluate(y, _onehot([BP, FP, TP]), list(LABELS))["coverage_at_90_precision"] == 0.0


def test_coverage_never_splits_tied_confidences():
    # identical confidence for all four; a real threshold takes all or none (precision 0.75 < 0.9)
    y = np.array([BP, BP, BP, TP])
    proba = np.tile([0.1, 0.8, 0.1], (4, 1))
    assert evaluate(y, proba, list(LABELS))["coverage_at_90_precision"] == 0.0


def test_coverage_of_empty_input_is_zero():
    from triagecrew.model.metrics import _coverage_at_precision

    assert _coverage_at_precision(np.array([]), np.array([], dtype=bool)) == 0.0
