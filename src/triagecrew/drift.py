"""Drift: do today's incidents look like the ones the model was trained on?

Population Stability Index (PSI) per router feature and for the predicted-class mix. The reference is a small
profile of the training sample (decile bin edges and the share of incidents in each bin), stored with the model
bundle so the deployed app needs no training data. Usual reading: < 0.1 stable, 0.1-0.25 watch, > 0.25 drift.
"""

import numpy as np

LEVELS = (0.1, 0.25)
MIN_N = 500  # measured on live GUIDE incidents: at 120 noise alone reads "watch", from 500 no false alarms
MAX_N = 5000  # most recent incidents a report uses: plenty for PSI, bounded work per request
EPS = 1e-4  # an empty bin would make PSI infinite


def level(value: float) -> str:
    return "ok" if value < LEVELS[0] else "watch" if value < LEVELS[1] else "drift"


def psi(ref: np.ndarray, cur: np.ndarray) -> float:
    ref, cur = np.clip(ref, EPS, None), np.clip(cur, EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def _shares(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts = np.bincount(np.searchsorted(edges, values, side="left"), minlength=len(edges) + 1)
    return counts / max(len(values), 1)


def _mix(preds) -> dict[str, float]:
    labels, counts = np.unique(np.asarray(preds, dtype=str), return_counts=True)
    return {str(k): float(c / counts.sum()) for k, c in zip(labels, counts)}


def profile(X: np.ndarray, preds, columns: list[str]) -> dict:
    """Reference profile; `columns` is the model's feature order (rows of X and stored features follow it)."""
    feats = {}
    for i, col in enumerate(columns):
        edges = np.unique(np.quantile(X[:, i], np.linspace(0.1, 0.9, 9)))  # many features are mostly 0: fewer bins
        feats[col] = {"edges": edges.tolist(), "shares": _shares(X[:, i], edges).tolist()}
    return {"n": int(len(X)), "features": feats, "pred_mix": _mix(preds)}


def report(ref: dict, X: np.ndarray, preds) -> dict:
    n = len(preds)
    if n == 0:
        return {"n": 0, "level": "too_few", "pred_psi": None, "pred_mix": {}, "ref_pred_mix": ref["pred_mix"],
                "features": []}
    if X.shape[1] != len(ref["features"]):
        raise ValueError("stored features do not match the reference's columns (another model version?)")
    feats = [{"feature": col, "psi": round(psi(np.array(f["shares"]), _shares(X[:, i], np.array(f["edges"]))), 4)}
             for i, (col, f) in enumerate(ref["features"].items())]
    # below MIN_N the PSI is mostly noise: show it, but give no verdict per feature either
    feats = sorted(({**f, "level": level(f["psi"]) if n >= MIN_N else "too_few"} for f in feats),
                   key=lambda f: -f["psi"])
    mix = _mix(preds)
    labels = sorted(set(mix) | set(ref["pred_mix"]))
    pred_psi = round(psi(np.array([ref["pred_mix"].get(k, 0) for k in labels]),
                         np.array([mix.get(k, 0) for k in labels])), 4)
    worst = max([pred_psi] + [f["psi"] for f in feats])
    return {"n": n, "level": "too_few" if n < MIN_N else level(worst), "pred_psi": pred_psi, "pred_mix": mix,
            "ref_pred_mix": ref["pred_mix"], "features": feats}
