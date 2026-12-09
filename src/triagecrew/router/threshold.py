"""Fast-path router: auto-close clear noise, send everything else to the agent crew."""

from typing import Literal

import numpy as np

from triagecrew.data.columns import TP


def choose_threshold(
    p_tp: np.ndarray, y_is_tp: np.ndarray, pred_is_tp: np.ndarray, max_tp_autoclosed: float = 0.01
) -> float:
    """Largest t such that real attacks auto-closed (pred != TP and p_tp < t) stay within the cap.

    Returns 0.0 (nothing auto-closed) when the cap cannot be checked or met.
    """
    n_tp = int(y_is_tp.sum())
    if n_tp == 0:
        return 0.0  # no real attacks to check the cap against: close nothing
    allowed = int(np.floor(max_tp_autoclosed * n_tp))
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
        "cases": int(len(p_tp)),
        "autoclosed_share": float(closed.mean()) if len(p_tp) else 0.0,
        "tp_autoclosed_rate": float((closed & y_is_tp).sum() / n_tp) if n_tp else 0.0,
        "llm_cases_saved": int(closed.sum()),
    }
