"""Triage metrics: macro-F1, per-class P/R/F1, confusion, TP-missed rate, coverage at 90% precision."""

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from triagecrew.data.columns import TP


def _coverage_at_precision(conf: np.ndarray, correct: np.ndarray, target: float = 0.9) -> float:
    """Largest share of most-confident incidents whose precision is still >= target."""
    order = np.argsort(-conf, kind="stable")
    hits = np.cumsum(correct[order])
    precision = hits / np.arange(1, len(order) + 1)
    sorted_conf = conf[order]
    # a real threshold keeps or drops a whole group of equal confidences: cut only at group ends
    group_end = np.append(sorted_conf[1:] != sorted_conf[:-1], True)
    ok = np.nonzero((precision >= target) & group_end)[0]
    return float((ok[-1] + 1) / len(order)) if len(ok) else 0.0


def evaluate(y_true: np.ndarray, proba: np.ndarray, classes: list[str]) -> dict:
    y_true = np.asarray(y_true)
    pred = np.asarray(classes)[proba.argmax(axis=1)]
    p, r, f, s = precision_recall_fscore_support(y_true, pred, labels=classes, zero_division=0)
    is_tp = y_true == TP
    return {
        "macro_f1": float(f1_score(y_true, pred, labels=classes, average="macro", zero_division=0)),
        "per_class": {
            c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i, c in enumerate(classes)
        },
        "confusion": confusion_matrix(y_true, pred, labels=classes).tolist(),
        "tp_missed_rate": float((pred[is_tp] != TP).mean()) if is_tp.any() else 0.0,
        "coverage_at_90_precision": _coverage_at_precision(proba.max(axis=1), pred == y_true),
    }
