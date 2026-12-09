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


def _many_attacks(n_tp=5000, seed=0):
    rng = np.random.default_rng(seed)
    p_tp = np.concatenate([rng.uniform(0.0, 0.2, n_tp), rng.uniform(0.0, 0.2, n_tp)])
    y_is_tp = np.array([True] * n_tp + [False] * n_tp)
    pred_is_tp = np.array([False] * (2 * n_tp))  # every attack missed by the model: worst case
    return p_tp, y_is_tp, pred_is_tp


def test_confidence_margin_closes_fewer_attacks_than_plain_cap():
    from scipy.stats import beta

    p_tp, y_is_tp, pred_is_tp = _many_attacks()
    plain = choose_threshold(p_tp, y_is_tp, pred_is_tp, max_tp_autoclosed=0.01)
    safe = choose_threshold(p_tp, y_is_tp, pred_is_tp, max_tp_autoclosed=0.01, confidence=0.95)
    assert 0.0 < safe < plain
    n = int(y_is_tp.sum())
    k = int((~pred_is_tp & (p_tp < safe) & y_is_tp).sum())
    assert beta.ppf(0.95, k + 1, n - k) <= 0.01  # 95% upper bound on the true rate is under 1%
    assert beta.ppf(0.95, k + 2, n - k - 1) > 0.01  # and one more closed attack would break it


def test_confidence_margin_needs_enough_attacks():
    # with 100 attacks even zero auto-closed cannot prove a rate under 1% at 95% confidence
    p_tp, y_is_tp, pred_is_tp = _many_attacks(n_tp=100)
    assert choose_threshold(p_tp, y_is_tp, pred_is_tp, 0.01, confidence=0.95) == 0.0
