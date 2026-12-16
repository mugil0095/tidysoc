"""Worker: takes queued incidents, scores and routes them, auto-closes the clear ones, sends the rest to the crew.

  python -m triagecrew.worker        # one worker; run more processes for more crew parallelism
"""

import json
import os
import random
import signal
import threading
import time
import traceback
import uuid

from triagecrew.crew.graph import run_case
from triagecrew.crew.store import CaseStore

SPOT_CHECK_RATE = 0.02


def process(job: dict, cases: CaseStore, model_info, crew, rng: random.Random, spot_rate: float = SPOT_CHECK_RATE,
            defer_s: float = 600) -> str:
    case_id = job["case_key"]
    key = tuple(case_id.split(":"))
    try:
        info = model_info(key, features=True)
        cases.add_scored(case_id, info["pred"], info["p_TP"], info.pop("features"))  # for drift; not in the audit
        if info["route"] == "fast_path":
            existing = cases.get(case_id)
            # a case left escalated by an LLM outage has no proposal, so the model's routing can still close it
            if not existing or (existing["status"] == "escalated" and existing["reason"] == "llm_unavailable"):
                if not existing:
                    cases.create(case_id, *key)
                cases.update(case_id, status="auto_closed", reason=f"model:{info['pred']}",
                             verdict_json=json.dumps({"grade": info["pred"], "source": "phase1_model"} | info,
                                                     default=str))
                cases.audit(case_id, "auto_closed", **info)
                if rng.random() < spot_rate:
                    cases.add_spot_check(case_id)
            cases.finish_job(job["job_id"], "done", "auto_closed")
            return "auto_closed"
        cases.audit(case_id, "routed_to_crew", **info)
        status = run_case(crew, cases, key)
        if status == "escalated" and cases.get(case_id)["reason"] == "llm_unavailable":
            cases.defer_job(job["job_id"], "llm_unavailable", defer_s)  # quota/outage: try again later
            return "deferred"
        cases.finish_job(job["job_id"], "done", status)
        return status
    except Exception as e:  # one bad incident must not stop the queue
        if not cases.get(case_id):
            cases.create(case_id, *key)
        cases.update(case_id, status="escalated", reason="worker_error")
        cases.audit(case_id, "escalated", reason="worker_error", error=type(e).__name__,
                    trace=traceback.format_exc(limit=3))
        cases.finish_job(job["job_id"], "failed", type(e).__name__)
        return "failed"


def run(cases: CaseStore, model_info, crew, stop: threading.Event, poll_s: float = 2.0, seed: int | None = None):
    worker, rng = f"w-{uuid.uuid4().hex[:8]}", random.Random(seed)
    while not stop.is_set():
        job = cases.claim_job(worker)
        if job is None:
            stop.wait(poll_s)
            continue
        print(time.strftime("%H:%M:%S"), job["case_key"], process(job, cases, model_info, crew, rng), flush=True)


def build_worker() -> tuple:
    """(case store, model scorer, crew graph) from the environment, ready for run()."""
    from pathlib import Path

    from triagecrew.crew.cli import _model_info, _store
    from triagecrew.crew.graph import build_crew
    from triagecrew.guardrails.input import DEFAULT_GUARD_MODEL, LocalClassifier, PromptGuard
    from triagecrew.llm.client import build_llm_from_env

    home = Path(os.environ.get("TRIAGECREW_HOME", "data/crew"))
    home.mkdir(parents=True, exist_ok=True)
    db = os.environ.get("DATABASE_URL")
    cases = CaseStore(db or home / "cases.db")
    guard = PromptGuard(LocalClassifier(os.environ.get("GUARD_MODEL", DEFAULT_GUARD_MODEL)))
    info = _model_info()
    golden = Path(os.environ.get("TRIAGECREW_MODEL_DIR", "models/phase1")) / "golden.json"
    if golden.exists():  # refuse to route with a model that scores differently from training
        import json

        from triagecrew.score import check_golden

        check_golden(info, json.loads(golden.read_text()))
    return cases, info, build_crew(_store(), cases, build_llm_from_env(), guard, info, db or home / "checkpoints.db")


def main() -> None:
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    run(*build_worker(), stop)


if __name__ == "__main__":
    main()
