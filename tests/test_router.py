import numpy as np

from triagecrew.data.columns import BP, TP
from triagecrew.router.threshold import choose_threshold, route, router_report


def test_threshold_respects_cap():
    # 100 real attacks: 98 predicted TP, 2 missed with low p_tp; 100 benign with low p_tp
    p_tp = np.concatenate([np.full(98, 0.9), [0.02, 0.04], np.linspace(0.0, 0.5, 100)])
    y_is_tp = np.array([True] * 100 + [False] * 100)
    pred_is_tp = np.array([True] * 98 + [False] * 2 + [False] * 100)
    t = choose_threshold(p_tp, y_is_tp, pred_is_tp, max_tp_autoclosed=0.01)
    closed_tp = (~pred_is_tp & (p_tp < t) & y_is_tp).sum()
    assert closed_tp <= 1
    assert t <= 0.04  # the second missed attack is never auto-closed
    assert t > 0.02  # but the threshold is as high as the cap allows


def test_tp_prediction_never_takes_fast_path():
    assert route(0.0, TP, threshold=0.5) == "crew"
    assert route(0.01, BP, threshold=0.5) == "fast_path"
    assert route(0.6, BP, threshold=0.5) == "crew"


def test_no_threshold_meets_cap_closes_nothing():
    p_tp = np.zeros(10)
    y_is_tp = np.array([True] * 5 + [False] * 5)
    pred_is_tp = np.zeros(10, dtype=bool)
    t = choose_threshold(p_tp, y_is_tp, pred_is_tp, max_tp_autoclosed=0.01)
    assert t == 0.0
    rep = router_report(p_tp, y_is_tp, pred_is_tp, t)
    assert rep["autoclosed_share"] == 0.0 and rep["llm_cases_saved"] == 0
