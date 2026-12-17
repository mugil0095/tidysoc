"""Fast-path router: auto-close clear noise, send everything else to the agent crew."""

from typing import Literal

import numpy as np
from scipy.stats import beta

from triagecrew.data.columns import TP

MAX_TP_AUTOCLOSED = 0.01  # design 5.2a: at most 1% of real attacks auto-closed (Plan 1 call)
CAP_CONFIDENCE = 0.95  # safety margin: the cap must hold at 95% confidence, not just on average


def _allowed_closed(n_tp: int, cap: float, confidence: float | None) -> int:
    """How many real attacks may be auto-closed on validation.

    Without `confidence`: floor(cap * n). With it: the largest k whose one-sided Clopper-Pearson
    upper bound on the true rate is still <= cap, or -1 if even k = 0 cannot prove it.
    """
    if confidence is None:
        return int(np.floor(cap * n_tp))
    ks = np.arange(0, min(n_tp, int(cap * n_tp) + 2))
    upper = beta.ppf(confidence, ks + 1, n_tp - ks)
    ok = np.nonzero(upper <= cap)[0]
    return int(ks[ok[-1]]) if len(ok) else -1


def choose_threshold(
    p_tp: np.ndarray,
    y_is_tp: np.ndarray,
    pred_is_tp: np.ndarray,
    max_tp_autoclosed: float = 0.01,
    confidence: float | None = None,
) -> float:
    """Largest t such that real attacks auto-closed (pred != TP and p_tp < t) stay within the cap;
    with `confidence`, within the cap at that statistical confidence (a safety margin).

    Returns 0.0 (nothing auto-closed) when the cap cannot be checked or met.
    """
    n_tp = int(y_is_tp.sum())
    if n_tp == 0:
        return 0.0  # no real attacks to check the cap against: close nothing
    allowed = _allowed_closed(n_tp, max_tp_autoclosed, confidence)
    if allowed < 0:
        return 0.0
    missed = np.sort(p_tp[y_is_tp & ~pred_is_tp])
    if allowed >= len(missed):
        return 1.0
    return float(missed[allowed])  # strict '<' keeps this TP and all above it on the crew path


def route(p_tp: float, predicted: str, threshold: float) -> Literal["fast_path", "crew"]:
    return "fast_path" if predicted != TP and p_tp < threshold else "crew"


def router_report(
    p_tp: np.ndarray, y_is_tp: np.ndarray, pred_is_tp: np.ndarray, threshold: float
) -> dict:
    closed = ~pred_is_tp & (p_tp < threshold)
    n_tp = int(y_is_tp.sum())
    return {
        "threshold": float(threshold),
        "cases": len(p_tp),
        "autoclosed_share": float(closed.mean()) if len(p_tp) else 0.0,
        "tp_autoclosed_rate": float((closed & y_is_tp).sum() / n_tp) if n_tp else 0.0,
        "llm_cases_saved": int(closed.sum()),
    }
