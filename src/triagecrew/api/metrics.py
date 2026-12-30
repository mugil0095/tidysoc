"""Prometheus text exposition for /metrics: totals only (no case ids, users or organisations in names or labels).
Written by hand: the format is a few lines and prometheus_client is not a runtime dependency."""

import threading
from bisect import bisect_left
from collections import Counter

BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)
DRIFT_LEVELS = {"too_few": -1, "ok": 0, "watch": 1, "drift": 2}
# Label values are fixed sets, so no free text reaches a label: the stages serve.py and worker.py set, and the
# escalation reasons crew/graph.py and worker.py write. Anything else is "other" (a test keeps both lists in step with the code).
STAGES = ("starting", "downloading data", "no data", "loading models", "running", "database error", "stopped",
          "failed")
ESCALATIONS = ("budget", "llm_unavailable", "llm_error", "schema", "policy", "citations", "disagrees_with_model",
               "no_action", "linked_attack", "similar_attack", "model_unsure", "input_guard:injection",
               "input_guard:guard_unavailable", "worker_error")


class Latency:
    """Request durations as a Prometheus histogram (cumulative buckets are made at render time)."""

    def __init__(self) -> None:
        self.lock, self.counts, self.total, self.n = threading.Lock(), [0] * (len(BUCKETS) + 1), 0.0, 0

    def observe(self, seconds: float) -> None:
        with self.lock:
            self.counts[bisect_left(BUCKETS, seconds)] += 1
            self.total += seconds
            self.n += 1

    def lines(self, name: str) -> list[str]:
        with self.lock:
            counts, total, n = list(self.counts), self.total, self.n
        out, running = [f"# TYPE {name} histogram"], 0
        for le, c in zip(BUCKETS, counts):
            running += c
            out.append(f'{name}_bucket{{le="{le}"}} {running}')
        return out + [f'{name}_bucket{{le="+Inf"}} {n}', f"{name}_sum {total}", f"{name}_count {n}"]


def _esc(v) -> str:
    return str("" if v is None else v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _gauge(out: list[str], name: str, help_: str, series: list[tuple[dict, float]]) -> None:
    out += [f"# HELP {name} {help_}", f"# TYPE {name} gauge"]
    for labels, value in series:
        tag = ",".join(f'{k}="{_esc(v)}"' for k, v in labels.items())
        out.append(f"{name}{{{tag}}} {value}" if tag else f"{name} {value}")


def render_database(cases, drift: dict | None) -> str:
    """The series read from the database. `drift`: {level: -1..2, worst_psi, retrain} of the production model, or
    None (series left out)."""
    out: list[str] = []
    for name, table, col, label in (("jobs", "jobs", "status", "status"), ("cases", "cases", "status", "status"),
                                    ("scored", "scored", "version", "version"),
                                    ("shadow_incidents", "shadow", "candidate", "candidate")):
        _gauge(out, f"triagecrew_{name}", f"Rows in {table} by {col}.",
               [({label: k}, v) for k, v in sorted(cases.counts(table, col).items(), key=lambda kv: str(kv[0]))])
    escalated = Counter()
    for reason, n in cases.escalations().items():
        escalated[reason if reason in ESCALATIONS else "other"] += n
    _gauge(out, "triagecrew_cases_escalated", "Escalated cases by reason.",
           [({"reason": k}, v) for k, v in sorted(escalated.items())])
    if drift is not None:
        _gauge(out, "triagecrew_drift_level", "Drift: -1 too few incidents, 0 ok, 1 watch, 2 drift.",
               [({}, drift["level"])])
        _gauge(out, "triagecrew_drift_worst_psi", "Largest PSI over the features and the predicted-grade mix.",
               [({}, drift["worst_psi"])])
        _gauge(out, "triagecrew_retrain_recommended", "1 if a retrain is recommended.",
               [({}, int(drift["retrain"]))])
    return "\n".join(out) + "\n"


def render_process(worker: dict | None, latency: Latency) -> str:
    """The series this process knows by itself."""
    w = worker or {}
    out: list[str] = []
    _gauge(out, "triagecrew_worker_stage", "1 for the worker's current stage (no series without a worker).",
           [({"stage": w["stage"] if w["stage"] in STAGES else "other"}, 1)] if w else [])
    _gauge(out, "triagecrew_worker_running", "1 while the worker runs.", [({}, int(w.get("stage") == "running"))])
    _gauge(out, "triagecrew_model_info", "Production and shadow model versions.",
           [({"production": w.get("model") or "", "shadow": w.get("shadow") or ""}, 1)])
    _gauge(out, "triagecrew_model_load_error", "1 if the production model failed to load.",
           [({}, int(bool(w.get("model_error"))))])
    _gauge(out, "triagecrew_shadow_error", "1 if the shadow model failed to load.",
           [({}, int(bool(w.get("shadow_error"))))])
    out += ["# HELP triagecrew_http_request_duration_seconds Request duration.",
            *latency.lines("triagecrew_http_request_duration_seconds")]
    return "\n".join(out) + "\n"
