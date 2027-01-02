"""Worker: takes queued incidents, scores and routes them, auto-closes the clear ones, sends the rest to the crew.

  python -m triagecrew.worker        # one worker; run more processes for more crew parallelism, each with
                                     # WORKER_IDLE_MAX_S=2: a worker is not woken by jobs another process queues
"""

import json
import os
import random
import signal
import threading
import time
import traceback
import uuid
from pathlib import Path

from triagecrew.crew.cli import _like_attacks, _with_all_of
from triagecrew.crew.graph import TP, kept_status, no_proposal_yet, proposal_id, run_case, settle
from triagecrew.crew.store import (
    ACTIVITY,
    COMPARED,
    DB_ERRORS,
    FIRST_UPLOAD_ORG,
    FOUND,
    GRADED,
    GRADINGS,
    LINKED,
    NEW_ALERTS,
    OWN_GRADES,
    SIMILAR,
    UNSURE,
    CaseStore,
    learned,
)

# People check 2% of the cases that close without them. Half at random: only that finds mistakes the model is sure of. Half
# where it was least sure: together they find almost 7 times as many real attacks as random checks alone (scripts/found_attacks.py).
SPOT_CHECK_RATE, LEAST_SURE_OF = 0.01, 100
# From this chance of a real attack on, a person is asked even if the model grades the incident otherwise (scripts/unsure.py).
ASK_FROM = 0.3
# An approval also settles new cases that ask for the very same action: for this long, and from this chance on (scripts/same_action.py).
COUNTS_S, SURE = 7 * 86400, 0.99
REGISTRY_CHECK_S = 30  # how soon a promotion takes effect
IDLE_MAX_S = 1800  # longest wait between looks for a job: Neon's free database sleeps after 5 idle minutes
DECIDING_S = 30  # a person is deciding on the case: look again then
RETRY_S, RETRY_MAX_S = 5, 600  # waits after a database error: the longest still lets a free database sleep


def load_model(bundle: Path):
    """The bundle's scorer, refused if it scores its golden incidents differently from training."""
    from triagecrew.crew.cli import _model_info
    from triagecrew.score import check_golden

    info = _model_info(bundle)
    if (bundle / "golden.json").exists():
        check_golden(info, json.loads((bundle / "golden.json").read_text()))
    return info


class ModelLoadError(RuntimeError):
    """The production model cannot load and there is no loaded one to keep (the worker's start)."""


class ProductionModel:
    """Scores with the registry's production version. Starting from the registry means a restarted worker lands
    on the promoted version; `refresh()` switches a running one. A version that fails to load is not used: the
    worker keeps the model it has (the error shows in /api/status) and does not retry until production changes."""

    def __init__(self, cases: CaseStore, load=load_model):
        self.cases, self.load = cases, load
        self.version = self.info = self.error = self.failed = None
        self.refresh()

    def refresh(self) -> None:
        prod = self.cases.production()
        if prod is None and self.info is None:
            raise RuntimeError("no production model registered")
        if prod is not None and prod["version"] == self.version:
            self.failed = self.error = None  # back on the model this worker kept (a rollback): nothing is wrong
            return
        if prod is None or prod["version"] == self.failed:
            return
        try:
            info = self.load(Path(prod["path"]))
        except Exception as e:
            error = f"could not load {prod['version']}: {type(e).__name__}: {e}"[:300]
            self.failed, self.error = prod["version"], error  # before the audit: if that fails, no second load
            self.cases.audit(f"model:{prod['version']}", "model_load_failed", error=f"{type(e).__name__}: {e}"[:300])
            if self.info is None:
                raise ModelLoadError(error) from e
            return
        self.info, self.version, self.failed, self.error = info, prod["version"], None, None
        self.cases.audit(f"model:{self.version}", "model_loaded")

    def __call__(self, key, **kw) -> dict:
        return self.info(key, **self.cases.history(key), **kw) | {"model_version": self.version}


class ShadowModel:
    """The newest candidate, scoring the same incidents as production in the shadow: its scores are stored for
    comparison and never route, close or audit anything. A candidate that fails to load or its golden check is not
    shadowed (and not retried until the candidate changes), so it never collects the incidents promotion needs."""

    def __init__(self, cases: CaseStore, load=load_model):
        self.cases, self.load = cases, load
        self.version = self.info = self.error = None
        self.refresh()

    def refresh(self) -> None:
        cand = self.cases.candidate()
        version = cand["version"] if cand else None
        if version == self.version:
            return
        self.version, self.info, self.error = version, None, None
        if cand is None:
            return
        try:
            self.info = self.load(Path(cand["path"]))
        except Exception as e:
            self.error = f"could not load candidate {version}: {type(e).__name__}: {e}"[:300]
            self.cases.audit(f"model:{version}", "model_load_failed", error=self.error)
        else:
            self.cases.audit(f"model:{version}", "shadow_loaded")


def dealt_with(cases: CaseStore, case: dict) -> bool:
    """A person has decided or graded the case, or the safety check has stopped it: the worker leaves it as it is."""
    return bool(case["status"] in ("actioned", "rejected", "deciding") or (case["reason"] or "").startswith("input_guard")
                or cases.labels(case["case_id"]) or cases.approvals(case["case_id"]))


def start_over(cases: CaseStore, case_id: str, info: dict, reason: str) -> bool:
    """A finished case was scored again (`info`), with its organisation's own grades or with new alerts: True if it has
    to be investigated again, and is the worker's. Own grades: only if the grade changed. New alerts: always, except that
    harmless ones never take a case away from the person it waits for: anybody could send those.
    What a person decided or graded stands, and so does a stop by the safety check. So an attack that people found is
    investigated only if the store reopened it, or if the agents have not looked at it yet."""
    case = cases.get(case_id)
    if not case or no_proposal_yet(case):  # also one that was cut off after it had started over
        return True
    if dealt_with(cases, case):
        if "own_grades" in info:  # an uploader's
            cases.audit(case_id, COMPARED, **info)
        return False
    if reason == NEW_ALERTS:
        again = info["pred"] == TP or case["status"] not in ("awaiting_approval", "escalated")
    else:
        last = next((json.loads(e["detail_json"]) for e in reversed(cases.audit_log(case_id)) if e["event"] in GRADINGS), {})
        again = info["pred"] != last.get("pred")
    if again:
        if not cases.claim(case_id, case["status"], "investigating"):  # somebody has just started deciding
            return False
        if cases.approvals(case_id):  # or has just decided: an approval never counts for another proposal
            cases.claim(case_id, "investigating", case["status"])
            return False
    cases.audit(case_id, "graded_again", because=reason, **info)
    return again


def approved_before(cases: CaseStore, case: dict, info: dict) -> str | None:
    """The case whose approval also counts for `case`, which has come to wait for the very same action: there it still stands, as many
    people as it takes here have approved it in the last COUNTS_S, and every device and account that this case involves was in that one.
    None if neither the model (`info`) nor a person is sure that this is an attack, or if a person has graded a case in which the action
    stands as harmless. At an uploader's organisation the model's chance does not count: too few tests (scripts/new_customer.py)."""
    case_id, graded = case["case_id"], cases.own_grades(case["org_id"])
    sure = graded[case_id] == TP if case_id in graded else info["p_TP"] >= SURE and "own_grades" not in info
    stands = cases.approved(case, time.time() - COUNTS_S) if sure else {}
    enough = [c for c, people in stands.items() if people >= case["approvers_needed"]]
    if not enough or any(graded.get(c, TP) != TP for c in stands):
        return None
    return next(iter(_with_all_of(case_id, enough)), None)


def process(job: dict, cases: CaseStore, model_info, crew, rng: random.Random, spot_rate: float = SPOT_CHECK_RATE,
            defer_s: float = 600, shadow: ShadowModel | None = None) -> str:
    """Scores and routes one incident. A database error is raised and the job may run again from the start: inserts
    ignore what is there, and a case that got a final status, or a proposal someone can act on, keeps it."""
    case_id = job["case_key"]
    key = tuple(case_id.split(":"))

    def alerts() -> int:
        return sum(e["event"] == "new_alerts" for e in cases.audit_log(case_id))

    def spot_check() -> None:
        """The case has just closed without a person."""
        if int(key[0]) < FIRST_UPLOAD_ORG:
            for pick in {case_id if rng.random() < spot_rate else None, cases.least_sure(LEAST_SURE_OF)} - {None}:
                cases.add_spot_check(pick)

    def done(status: str) -> str:
        found = cases.attacks_found([case_id, *linked])
        if case_id in found:
            for other in linked:
                cases.hand_over(other, LINKED, attack=case_id)
        elif (found and cases.hand_over(case_id, LINKED, attack=found[0])) or (
                similar and cases.hand_over(case_id, SIMILAR, **similar)) or (unsure and cases.hand_over(case_id, UNSURE)):
            status = "escalated"
        # like an attack that people found: this one, if it has just closed, or after their answer here those that closed before
        closed = [i for i in cases.closed(key[0]) if case_id in found or i == key[1]]
        for case, attack in _like_attacks(key[0], closed, cases.found(key[0])).items():
            if cases.hand_over(case, SIMILAR, **attack) and case == case_id:
                status = "escalated"
        cases.finish_job(job["job_id"], "done", status)
        # what came in meanwhile: add_alerts(), grade_again() and attack_found() pass over a job that is being worked on
        graded = bool(cases.labels(case_id))  # counts for the next step, though the model is not told
        if alerts() > seen:
            cases.run_again(case_id, NEW_ALERTS)
        elif learned(len(cases.history(key).get("grades", ())) + graded) > learned(info.get("own_grades", 0) + graded):
            cases.run_again(case_id, OWN_GRADES)
        elif cases.attacks_found([case_id]) and (cases.reopen(case_id) or cases.get(case_id)["status"] == "investigating"):
            cases.run_again(case_id, FOUND)
        return status

    try:
        seen = alerts()  # before any evidence is read
        info = model_info(key, features=True)
        linked = info.pop("linked")  # the organisation's other incidents with an alert of this one; not for the audit
        similar = info.get("similar_attack")
        unsure = info["pred"] != TP and info["p_TP"] >= ASK_FROM  # in both cases a person reads what the agents have to say
        # for drift, tagged with the model that scored it; the features stay out of the audit
        cases.add_scored(case_id, info["pred"], info["p_TP"], info.pop("features"), info.get("model_version"))
        if shadow is not None and shadow.info is not None:
            try:  # stored for comparison only: nothing the candidate says changes what happens to the incident
                cases.add_shadow(case_id, shadow.version, info, shadow.info(key, **cases.history(key)))
                shadow.error = None  # an earlier incident's failure is over
            except DB_ERRORS:
                raise
            except Exception as e:
                shadow.error = f"shadow scoring failed: {type(e).__name__}: {e}"[:300]
        if not cases.get(case_id) and any(lb["source"] == "upload" for lb in cases.labels(case_id)):
            # graded before it came here: the model learns from it, and the agents need not look
            cases.create(case_id, *key, status="closed_by_person", reason=GRADED)
            cases.audit(case_id, "graded_before", **info)
            return done("closed_by_person")
        if job["reason"] in (OWN_GRADES, NEW_ALERTS, FOUND) and not start_over(cases, case_id, info, job["reason"]):
            return done(cases.get(case_id)["status"])
        if info["route"] == "fast_path" and not (similar or unsure or cases.attacks_found([case_id])):
            existing = cases.get(case_id)
            # a case left by an LLM outage or by a worker that died mid-investigation has no proposal a person
            # could have decided on, so the model's routing can still close it
            kept = kept_status(crew, cases, existing)
            if kept == "deciding":
                cases.defer_job(job["job_id"], "deciding", DECIDING_S)
                return "deferred"
            if not kept:
                if not existing:
                    cases.create(case_id, *key)
                cases.update(case_id, status="auto_closed", reason=f"model:{info['pred']}", proposal_json=None,
                             verdict_json=json.dumps({"grade": info["pred"], "source": "phase1_model"} | info,
                                                     default=str))
                cases.audit(case_id, "auto_closed", **info)
                spot_check()
            return done("auto_closed")
        cases.audit(case_id, "routed_to_crew", **info)
        status = run_case(crew, cases, key)
        if status == "awaiting_approval":
            case = cases.get(case_id)
            if on := approved_before(cases, case, info):
                settle(crew, cases, on, {case_id: proposal_id(case)}, before=True)
                status = cases.get(case_id)["status"]
        if status == "deciding":
            cases.defer_job(job["job_id"], "deciding", DECIDING_S)
            return "deferred"
        if status == "escalated" and cases.get(case_id)["reason"] == "llm_unavailable":
            cases.defer_job(job["job_id"], "llm_unavailable", defer_s)  # quota/outage: try again later
            return "deferred"
        if status == "closed_no_action" and not (similar or unsure):
            spot_check()
        return done(status)
    except DB_ERRORS:  # not this incident's fault
        raise
    except Exception as e:  # one bad incident must not stop the queue
        case = cases.get(case_id)
        if not case:
            cases.create(case_id, *key)
        if not case or no_proposal_yet(case) or not dealt_with(cases, case):
            cases.update(case_id, status="escalated", reason="worker_error")
            cases.audit(case_id, "escalated", reason="worker_error", error=type(e).__name__,
                        trace=traceback.format_exc(limit=3))
        cases.finish_job(job["job_id"], "failed", type(e).__name__)
        return "failed"


def idle(stop: threading.Event, seconds: float, writes: int) -> None:
    """Waits without touching the database, until `stop` or a write by this process since it had made `writes`."""
    end = time.monotonic() + seconds
    while ACTIVITY.writes == writes and (left := end - time.monotonic()) > 0 and not stop.wait(min(1, left)):
        pass


def run(cases: CaseStore, model: ProductionModel, crew, stop: threading.Event, poll_s: float = 2.0,
        seed: int | None = None, status: dict | None = None, shadow: ShadowModel | None = None):
    """`status`: a dict to keep the model versions (and any load error) in, shown by /api/status.
    With no job ready the waits grow from `poll_s` to WORKER_IDLE_MAX_S (environment), never past the next due job;
    a write by this process ends them, one by another process does not (docs/runbooks/backlog.md).
    A database error is retried until the database answers; any other error ends the worker."""
    worker, rng, checked = f"w-{uuid.uuid4().hex[:8]}", random.Random(seed), time.monotonic()
    idle_max = float(os.environ.get("WORKER_IDLE_MAX_S") or IDLE_MAX_S)
    polls_often = idle_max <= REGISTRY_CHECK_S
    delay, seen, retry_s = poll_s, None, 0

    def report(**stage) -> None:
        if status is not None:
            status.update(model=model.version, model_error=model.error,
                          shadow=shadow.version if shadow and shadow.info else None,
                          shadow_error=shadow.error if shadow else None, **stage)

    def persist(step):
        """What step() returns, tried again after a growing wait while the database fails; None if stopped."""
        nonlocal retry_s
        while True:
            try:
                if retry_s:
                    cases.requeue_own(worker)
                result = step()
            except DB_ERRORS as e:
                retry_s = min(retry_s * 4, RETRY_MAX_S) or RETRY_S
                print(f"{time.strftime('%H:%M:%S')} database error, next try in {retry_s} s: {type(e).__name__}: {e}",
                      flush=True)
                # the text can name the host and user, and the demo's visitors see the status
                report(stage="database error", error=f"{type(e).__name__} (details in the log)")
                idle(stop, retry_s, ACTIVITY.writes)
                if stop.is_set():
                    return None
                continue
            if retry_s:
                retry_s = 0
                report(stage="running", error=None)
            return result

    def repair() -> None:
        if requeued := cases.requeue_stuck():
            print(f"requeued {requeued} job(s) whose case was left investigating", flush=True)
        if pruned := cases.prune():
            print(f"dropped {pruned} scored/shadow row(s) older than 60 days", flush=True)

    def look() -> tuple[float, int] | None:
        """Processes a ready job, or returns how long to wait for one and the writes counted before looking."""
        nonlocal checked, delay, seen
        writes = ACTIVITY.writes  # before looking for a job: one queued from here on ends the wait
        due = cases.next_due()
        ready = due is not None and due <= time.time()
        changed = writes != seen  # since the last look that read the registry: there may be a promotion
        if ready or polls_often:
            read_registry = time.monotonic() - checked > REGISTRY_CHECK_S
        else:  # going idle: now, as the next look can be half an hour away
            read_registry = changed
        if read_registry:  # before the claim: an error here must not leave a job claimed
            model.refresh()
            if shadow is not None:
                shadow.refresh()
            checked = time.monotonic()
            report()
        if read_registry or polls_often:
            seen = writes
        if ready:
            cases.release_decisions()  # before the job: it may be that case's, and would be put off again
        if ready and (job := cases.claim_job(worker)):
            print(time.strftime("%H:%M:%S"), job["case_key"], process(job, cases, model, crew, rng, shadow=shadow),
                  flush=True)
            return None
        if changed:
            delay = poll_s
        wait = min(delay, idle_max) if due is None else min(delay, idle_max, due - time.time())
        delay = min(delay * 4, idle_max)
        return max(1, wait), writes  # at least 1 s: a due job that is not ours is being taken by another worker

    persist(repair)
    report()
    while not stop.is_set():
        if pause := persist(look):
            idle(stop, *pause)


def build_worker() -> tuple:
    """(case store, production model, crew graph, shadow model) from the environment, ready for run()."""
    from triagecrew.crew.cli import _store
    from triagecrew.crew.graph import build_crew
    from triagecrew.guardrails.input import DEFAULT_GUARD_MODEL, LocalClassifier, PromptGuard
    from triagecrew.llm.client import build_llm_from_env
    from triagecrew.score import register_bundles

    home = Path(os.environ.get("TRIAGECREW_HOME", "data/crew"))
    home.mkdir(parents=True, exist_ok=True)
    db = os.environ.get("DATABASE_URL")
    cases = CaseStore(db or home / "cases.db")
    guard = PromptGuard(LocalClassifier(os.environ.get("GUARD_MODEL", DEFAULT_GUARD_MODEL)))
    register_bundles(cases)  # the bundles this release ships; new ones arrive as candidates
    model = ProductionModel(cases)
    crew = build_crew(_store(), cases, build_llm_from_env(), guard, model, db or home / "checkpoints.db")
    return cases, model, crew, ShadowModel(cases)


def main() -> None:
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    cases, model, crew, shadow = build_worker()
    run(cases, model, crew, stop, shadow=shadow)


if __name__ == "__main__":
    main()
