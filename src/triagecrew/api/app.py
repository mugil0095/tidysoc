"""HTTP API over the case store. The worker investigates; the API reads, queues and records human decisions.

  uvicorn --factory triagecrew.api.app:from_env
"""

import hashlib
import hmac
import json
import os
import time
import traceback
from collections import Counter, defaultdict, deque
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from triagecrew.api.auth import User, check_key, require
from triagecrew.api.metrics import DRIFT_LEVELS, Latency, render_database, render_process
from triagecrew.crew.graph import NotCounted, build_crew, case_summary, decide, same_action, settle, undo
from triagecrew.crew.store import ACTIVITY, DB_ERRORS, FIRST_UPLOAD_ORG, LABEL_ROLES, LEARN_AT, CaseStore
from triagecrew.drift import MAX_N, report
from triagecrew.ingest import (
    LABEL_COLS,
    MAX_ROWS,
    REQUIRED,
    STRING_COLS,
    TEMPLATE,
    grades_in,
    parse_upload,
    save,
    typed_ids,
    typed_names,
)
from triagecrew.ingest import MAX_BYTES as MAX_UPLOAD
from triagecrew.router.threshold import CAP_CONFIDENCE, MAX_TP_AUTOCLOSED

MAX_BODY = 8 * 1024
SHADOW_MIN = 200  # live incidents a candidate must have shadow-scored before it may be promoted
RETRAIN_LABELS = 200  # new labels from people that make a retrain worth it (Phase 4 plan, Task 7)
# for people who signed in without having been given a role: the free database and LLM quota are shared by everyone
UPLOADS_A_DAY, INCIDENTS_A_FILE = 5, 50
GUEST = "public:guest"  # every visitor of the public demo; ":" is never in a Hugging Face user name
PUBLIC_DETAIL = {"pred", "p_TP", "top_features", "route", "own_grades", "flagged", "evidence_items", "grade", "llm_grade",
                 "confidence", "action", "target", "approvers_needed", "approve", "reason", "status", "because", "rows",
                 "decided", "attack", "shared", "case", "similar_attack", "also", "on", "since"}
DIGITS = r"^\d{1,15}$"  # GUIDE ids, uploaders' organisations (1,000,000+) and pseudonymised ids (13-15 digits)


class Incident(BaseModel):
    model_config = ConfigDict(extra="forbid")
    org_id: str = Field(pattern=DIGITS)
    incident_id: str = Field(pattern=DIGITS)


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approve: bool
    proposal_id: str = Field(max_length=64)  # of the case as the person saw it (GET /cases/{id})
    same_action: dict[str, str] = {}  # as it listed them: an approval counts for these too


class Grade(BaseModel):
    model_config = ConfigDict(extra="forbid")
    grade: Literal["TruePositive", "BenignPositive", "FalsePositive"]


class Promote(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str = Field(max_length=40)  # the candidate the admin saw the checks for


class Rollback(BaseModel):
    model_config = ConfigDict(extra="forbid")
    to: str = Field(max_length=40)  # the version the admin saw as the one to restore



def without_names(parts: dict, reader: str) -> dict:
    """A case's history for people without a role here: what happened, no internal errors, and not who did it, except
    what the `reader` did."""
    def keep(rows, *names):
        return [{k: v for k, v in r.items() if k in names or v == reader} for r in rows]
    audit = [e | {"detail_json": json.dumps({k: v for k, v in json.loads(e["detail_json"] or "{}").items()
                                             if k in PUBLIC_DETAIL or v == reader})} for e in parts["audit"]]
    return {"audit": audit, "approvals": keep(parts["approvals"], "decision", "ts"),
            "actions": keep(parts["actions"], "action", "target_col", "target_value", "ts"),
            "labels": keep(parts["labels"], "grade", "source", "ts")}


def promotion_checks(cases: CaseStore, cand: dict, prod: dict) -> list[dict]:
    """The gates a candidate must pass before it can be promoted, from its own folder and the shadow run (Phase 4
    plan, global constraints). Read on the server at the moment of promotion: nothing the browser sends counts."""
    folder = Path(cand["path"])
    try:
        card = json.loads((folder / "model.json").read_text())
    except (OSError, ValueError):
        card = {}
    metrics, comp = card.get("metrics") or {}, card.get("compared_with") or {}
    f1, base, upper = metrics.get("test_macro_f1"), comp.get("test_macro_f1"), (metrics.get("router") or {}).get(
        "tp_autoclosed_upper")
    if not comp:
        f1_ok, f1_detail = False, "never compared with production (scripts/retrain.py --production)"
    elif comp.get("version") != prod["version"]:
        f1_ok, f1_detail = False, f"compared with {comp.get('version')}, but production is {prod['version']}: retrain"
    else:
        f1_ok = f1 is not None and base is not None and f1 >= base
        f1_detail = (f"{cand['version']} {f1 if f1 is None else round(f1, 4)} vs {prod['version']} "
                     f"{base if base is None else round(base, 4)} on the same {comp.get('test_incidents')} test incidents")
    missing = [f for f in ("golden.json", "requirements-lock.txt") if not (folder / f).exists()]
    shadowed = len(cases.shadow_rows(cand["version"]))
    return [
        {"check": "test macro-F1 not below production", "ok": f1_ok, "detail": f1_detail},
        {"check": f"router auto-closes at most {MAX_TP_AUTOCLOSED:.0%} of real attacks "
                  f"({CAP_CONFIDENCE:.0%} confidence)",
         "ok": upper is not None and upper <= MAX_TP_AUTOCLOSED,
         "detail": "no bound in model.json" if upper is None else f"upper bound {upper:.2%} on the test split"},
        {"check": "golden scores and version lock present", "ok": not missing,
         "detail": "missing " + ", ".join(missing) if missing else "both present"},
        {"check": f"shadow-scored at least {SHADOW_MIN} live incidents", "ok": shadowed >= SHADOW_MIN,
         "detail": f"{shadowed} of {SHADOW_MIN}"},
    ]


def create_app(cases: CaseStore, graph, decisions_per_minute: int = 30, worker: dict | None = None,
               drift_reference=None, clock=time.time) -> FastAPI:
    """`worker`: a live dict {stage, error, model} kept by whoever runs the worker (serve.py), if any.
    `drift_reference(model)`: a registry row's training profile (triagecrew.drift.profile), or None.
    `clock`: seconds, injectable so a test can move the metrics' one-hour drift cache."""
    app = FastAPI(title="triagecrew", docs_url=None, redoc_url=None)
    latency, drift_cache, snapshot = Latency(), {}, {"at": None, "text": ""}
    recent: dict[str, deque] = defaultdict(deque)  # shortcut: per-process limiter; move to Postgres/Redis if >1 API replica

    @app.middleware("http")
    async def limit_body(request: Request, call_next):
        if "transfer-encoding" in request.headers:  # a chunked body has no length to check, and login comes after reading
            return JSONResponse({"detail": "send a Content-Length"}, status_code=411)
        limit = MAX_UPLOAD if request.url.path.endswith("/alerts") else MAX_BODY
        if int(request.headers.get("content-length") or 0) > limit:
            return JSONResponse({"detail": "body too large"}, status_code=413)
        return await call_next(request)

    @app.middleware("http")  # added last = outermost: times everything, the 413s included
    async def timed(request: Request, call_next):
        start = time.perf_counter()
        try:
            return await call_next(request)
        finally:
            latency.observe(time.perf_counter() - start)

    def rate_limited(user: User) -> None:
        q, now = recent[user.sub], time.monotonic()
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= decisions_per_minute:
            raise HTTPException(429, "too many decisions; wait a minute")
        q.append(now)

    def hidden(case_id: str, user: User, owners: dict | None = None) -> bool:
        """Cases from someone's uploaded alerts are theirs (and admins'); GUIDE cases are visible to everyone."""
        if user.role == "admin":
            return False
        org = int(case_id.split(":", 1)[0]) if case_id.split(":", 1)[0].isdigit() else None
        owner = (owners if owners is not None else cases.org_owners()).get(org)
        return owner is not None and owner != user.sub

    def existing(case_id: str, user: User) -> dict:
        case = cases.get(case_id)
        if not case or hidden(case_id, user):  # same answer as a missing case: says nothing about others' data
            raise HTTPException(404, "no such case")
        return case

    def may_decide(case_id: str, user: User) -> dict:
        """The case. Approvers decide on every one they can see, others who may upload only on what they uploaded."""
        case = existing(case_id, user)
        if user.role not in ("approver", "admin") and case_id not in cases.incidents(own_org(user)):
            raise HTTPException(403, "you can decide only on the incidents you uploaded")
        return case

    def own_org(user: User) -> int | None:
        """The organisation of what the user uploaded; None, which matches no incident, before their first upload."""
        return next((org for org, owner in cases.org_owners().items() if owner == user.sub), None)

    @app.get("/healthz")
    def healthz():  # public: the worker's stage only, never its error text
        return {"ok": True} | ({"worker": worker["stage"]} if worker is not None else {})

    @app.get("/status")
    def status(user: User = Depends(require("viewer"))):
        owners = cases.org_owners()

        def totals(rows, key):  # without others' uploads: a total above the list would give them away
            return dict(Counter(r["status"] for r in rows if not hidden(r[key], user, owners)))
        return {"worker": worker, "jobs": totals(cases.jobs(), "case_key"), "cases": totals(cases.list_cases(), "case_id")}

    @app.get("/metrics")
    def metrics(request: Request):
        """Prometheus scrape: totals for the operator, behind METRICS_TOKEN (off, 404, while it is unset).
        The database part is read again only if something other than a scrape has used the database since (it is awake
        then anyway): a scrape every minute must not keep a free database from sleeping."""
        token = os.environ.get("METRICS_TOKEN")
        if not token:
            raise HTTPException(404, "not found")
        sent = request.headers.get("authorization", "")
        if not hmac.compare_digest(sent.encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "bad token")
        if snapshot["at"] != (ACTIVITY.uses, ACTIVITY.writes):
            writes = ACTIVITY.writes  # before the reads: a write during them makes the next scrape read again
            text = render_database(cases, drift_totals())
            snapshot.update(at=(ACTIVITY.uses, writes), text=text)
        return PlainTextResponse(snapshot["text"] + render_process(worker, latency),
                                 media_type="text/plain; version=0.0.4")

    def drift_totals() -> dict | None:
        """Drift of the last 24 h for the production model, computed at most once an hour (it reads every row scored
        in those 24 h); None without a production model or a reference."""
        model = cases.production()
        ref = drift_reference(model) if model and drift_reference else None
        if ref is None:
            return None
        now = clock()
        if drift_cache.get("version") != model["version"] or now - drift_cache["at"] >= 3600:
            health = window_report(model, ref, 24, lambda case_id: True)
            worst = max([f["psi"] for f in health["features"]] + [health["pred_psi"] or 0.0])  # None when empty
            drift_cache.update(version=model["version"], at=now, value={
                "level": DRIFT_LEVELS[health["level"]], "worst_psi": worst,
                "retrain": retrain_advice(health, model)["recommended"]})
        return drift_cache["value"]

    @app.post("/incidents")
    def submit(body: Incident, user: User = Depends(require("admin"))):
        job = cases.enqueue((body.org_id, body.incident_id), source=f"api:{user.sub}")
        ACTIVITY.count(wrote=True)  # wake the worker even if another process had queued it: someone is waiting
        return {"job_id": job}

    @app.get("/cases")
    def list_cases(status: str | None = None, user: User = Depends(require("viewer"))):
        owners, graded = cases.org_owners(), cases.gradings()
        return [{k: c[k] for k in ("case_id", "status", "reason", "approvers_needed", "created_at", "updated_at")}
                | {"grade": graded.get(c["case_id"], {}).get("pred"), "p_tp": graded.get(c["case_id"], {}).get("p_TP"),
                   "proposal": json.loads(c["proposal_json"] or "null"),
                   "summary": (json.loads(c["verdict_json"] or "null") or {}).get("summary")}
                for c in cases.list_cases(status) if not hidden(c["case_id"], user, owners)]

    @app.get("/cases/{case_id}")
    def get_case(case_id: str, user: User = Depends(require("viewer"))):
        case = existing(case_id, user)
        parts = {"audit": cases.audit_log(case_id), "approvals": cases.approvals(case_id),
                 "actions": cases.actions(case_id), "labels": cases.labels(case_id)}
        same = same_action(cases, case) if case["status"] == "awaiting_approval" else {}
        stands_in = cases.stands_in(case) if case["status"] == "actioned" else []
        return case_summary(cases, case_id) | {"same_action": same, "stands_in": stands_in} | (
            without_names(parts, user.sub) if user.sub == GUEST or user.role == "uploader" else parts)

    def settle_others(case_id: str, also: dict[str, str]) -> None:
        try:
            settle(graph, cases, case_id, also)
        except DB_ERRORS:  # those left wait on
            traceback.print_exc()

    @app.post("/cases/{case_id}/decision")
    def decision(case_id: str, body: Decision, later: BackgroundTasks, user: User = Depends(require("uploader"))):
        """Once an approved action has run, that settles the other cases which the page listed, if they still wait for the same
        one: after the answer, as each takes about a second. Should the app stop meanwhile, the rest wait on in everybody's list."""
        rate_limited(user)
        try:
            case = may_decide(case_id, user)
            people = {a["approver"] for a in cases.approvals(case_id)} | {user.sub}
            listed = body.same_action if body.approve and len(people) >= case["approvers_needed"] else {}  # the action runs now
            also = {c: seen for c, seen in same_action(cases, case).items() if listed.get(c) == seen} if listed else {}
            status = decide(graph, cases, case_id, user.sub, body.approve, body.proposal_id,
                            **({"also": list(also)} if also else {}))
            if also and status == "actioned":
                later.add_task(settle_others, case_id, also)
                return {"status": status, "also": len(also)}
            return {"status": status}
        except NotCounted as e:
            raise HTTPException(409, str(e)) from None
        except DB_ERRORS:
            traceback.print_exc()  # for the log only: the text can name the host and user
            raise HTTPException(503, "The database did not answer, so your decision may or may not have been recorded. "
                                     "Open the case and decide again: that is safe, nobody is counted twice. If the "
                                     "case shows 'deciding', wait 5 minutes first.") from None

    @app.post("/cases/{case_id}/undo")
    def take_back(case_id: str, user: User = Depends(require("uploader"))):
        """Whoever may decide on a case may also undo its action, alone even if two had to approve it: somebody may be waiting
        to get back to work."""
        rate_limited(user)
        may_decide(case_id, user)
        try:
            return {"status": "undone", "also": undo(cases, case_id, user.sub)}
        except NotCounted as e:
            raise HTTPException(409, str(e)) from None

    @app.get("/spot-checks")
    def spot_checks(user: User = Depends(require("analyst"))):
        owners = cases.org_owners()
        return [c for c in cases.spot_checks() if not hidden(c["case_id"], user, owners)]

    @app.post("/spot-checks/{case_id}")
    def spot_check(case_id: str, body: Grade, user: User = Depends(require("analyst"))):
        if hidden(case_id, user):
            raise HTTPException(404, "no such case")
        if not cases.record_spot_check(case_id, user.sub, body.grade):
            raise HTTPException(409, "no open spot-check for this case")
        cases.record_grades({case_id: body.grade}, user.sub, user.role, "spot_check", "spot_check")
        return {"ok": True}

    @app.post("/cases/{case_id}/grade")
    def grade(case_id: str, body: Grade, user: User = Depends(require("uploader"))):
        """For an uploaded incident, the grade is also part of the history its organisation's other cases are scored
        with."""
        rate_limited(user)
        if case_id not in cases.incidents(own_org(user)):  # one's own may be graded before the worker gets to it
            existing(case_id, user)
            if user.role == "uploader":
                raise HTTPException(403, "you can grade only the incidents you uploaded")
        cases.record_grades({case_id: body.grade}, user.sub, user.role, "correction")
        if (org := int(case_id.split(":")[0])) >= FIRST_UPLOAD_ORG:
            cases.grade_again(org)
        return {"ok": True}

    @app.get("/model/health")
    def model_health(hours: int = Query(24, ge=1, le=720), user: User = Depends(require("viewer"))):
        """Drift of the last `hours` of scored incidents against the training profile, plus the daily mix.
        Others' uploads are left out: even a count and mix could tell a visitor about someone's incident."""
        model = cases.production()
        if model is None:
            return {"available": False, "detail": "no production model registered yet"}
        ref = drift_reference(model) if drift_reference else None
        if ref is None:
            return {"available": False, "detail": "no drift reference for this model"}
        now, owners = time.time(), cases.org_owners()
        health = window_report(model, ref, hours, lambda case_id: not hidden(case_id, user, owners))
        rows = [r for r in cases.scored(since=now - 14 * 86400, features=False)
                if not hidden(r["case_id"], user, owners)]
        by_day = defaultdict(list)
        for r in rows:
            by_day[time.strftime("%Y-%m-%d", time.gmtime(r["ts"]))].append(r["pred"])
        daily = [{"day": d, "n": len(p), "pred_mix": {k: round(v / len(p), 4) for k, v in sorted(Counter(p).items())}}
                 for d, p in sorted(by_day.items())]
        health = health | {"daily": daily}
        return health | {"retrain": retrain_advice(health, model)}

    def window_report(model: dict, ref: dict, hours: int, keep) -> dict:
        """The drift report of the model's incidents scored in the last `hours`, those whose case id `keep` allows."""
        recent = cases.scored(since=time.time() - hours * 3600, limit=MAX_N, version=model["version"])
        capped = len(recent) == MAX_N
        recent = [r for r in recent if keep(r["case_id"])]
        X = np.array([r["features"] for r in recent], dtype=float)  # empty window: report() needs no columns
        return report(ref, X, [r["pred"] for r in recent]) | {
            "model_version": model["version"], "hours": hours, "capped": capped}

    def retrain_advice(health: dict, model: dict) -> dict:
        """A retrain is worth it after 200 new labels from people (the ones scripts/retrain.py would use) since this
        model became production, or once the incidents have drifted (a verdict needs MIN_N incidents)."""
        new = sum(1 for lb in cases.latest_labels()
                  if lb["ts"] > model["ts"] and lb["role"] in LABEL_ROLES
                  and int(lb["case_id"].split(":", 1)[0]) < FIRST_UPLOAD_ORG)
        reasons = [f"{new} new labels from people since {model['version']} became production"] \
            if new >= RETRAIN_LABELS else []
        if health["level"] == "drift":  # what changed is in `health`
            reasons.append("recent alerts look different from its training data")
        return {"recommended": bool(reasons), "reasons": reasons, "new_labels": new, "min_labels": RETRAIN_LABELS}

    @app.get("/model/shadow")
    def model_shadow(user: User = Depends(require("viewer"))):
        """The newest candidate against production on the same live incidents; others' uploads are left out."""
        cand = cases.candidate()
        if cand is None:
            return {"available": False, "detail": "no candidate model"}
        everything = cases.shadow_rows(cand["version"])
        owners = cases.org_owners()
        rows = [r for r in everything if not hidden(r["case_id"], user, owners)]
        labels = {lb["case_id"]: lb["grade"] for lb in cases.latest_labels()
                  if int(lb["case_id"].split(":", 1)[0]) < FIRST_UPLOAD_ORG}  # uploaders grade for themselves
        labelled = [r for r in rows if r["case_id"] in labels]
        changed = [r for r in rows if r["prod_route"] != r["cand_route"]]

        def share(hits: int, n: int) -> float | None:
            return round(hits / n, 4) if n else None
        return {"available": True, "candidate": cand["version"], "production": (cases.production() or {}).get("version"),
                "n": len(rows), "agreement": share(sum(r["prod_pred"] == r["cand_pred"] for r in rows), len(rows)),
                "route_changes": {"to_crew": sum(r["cand_route"] == "crew" for r in changed),
                                  "to_fast_path": sum(r["cand_route"] == "fast_path" for r in changed),
                                  "cases": [r["case_id"] for r in changed][:20]},
                "labelled": {"n": len(labelled),
                             "production_accuracy": share(sum(r["prod_pred"] == labels[r["case_id"]] for r in labelled),
                                                          len(labelled)),
                             "candidate_accuracy": share(sum(r["cand_pred"] == labels[r["case_id"]] for r in labelled),
                                                         len(labelled))},
                # the gate counts every shadowed incident: promotion is about the model, not what this user may see
                "gate": {"incidents": len(everything), "min_incidents": SHADOW_MIN,
                         "met": len(everything) >= SHADOW_MIN}}

    @app.get("/model/promotion")
    def promotion(user: User = Depends(require("viewer"))):
        """The candidate's checklist and the version a rollback would restore."""
        cand, prod, prev = cases.candidate(), cases.production(), cases.previous()
        checks = promotion_checks(cases, cand, prod) if cand and prod else []
        return {"candidate": cand and cand["version"], "production": prod and prod["version"], "checks": checks,
                "ready": bool(checks) and all(c["ok"] for c in checks), "rollback_to": prev and prev["version"]}

    @app.post("/model/promote")
    def promote(body: Promote, user: User = Depends(require("admin"))):
        """The candidate becomes production once every check passes; the worker switches within 30 s."""
        rate_limited(user)
        cand, prod = cases.candidate(), cases.production()
        if cand is None or prod is None or cand["version"] != body.version:
            raise HTTPException(409, f"{body.version} is not the candidate"
                                     + (f" ({cand['version']} is)" if cand else " (there is none)"))
        checks = promotion_checks(cases, cand, prod)
        if failed := [c for c in checks if not c["ok"]]:
            raise HTTPException(409, "not promoted: " + "; ".join(f"{c['check']} ({c['detail']})" for c in failed))
        if not cases.set_production(cand["version"], user.sub):
            raise HTTPException(409, "the registry changed; reload and try again")
        cases.audit(f"model:{cand['version']}", "model_promoted", by=user.sub, previous=prod["version"],
                    checks=checks, superseded=cases.supersede_candidates())
        return {"production": cand["version"], "previous": prod["version"]}

    @app.post("/model/rollback")
    def rollback(body: Rollback, user: User = Depends(require("admin"))):
        """Back to the model production replaced last. The replaced one is marked rolled_back: never restored,
        shadowed or promoted again (a fixed model ships as a new version)."""
        rate_limited(user)
        prev, prod = cases.previous(), cases.production()
        if prev is None or prod is None:
            raise HTTPException(409, "nothing to roll back to")
        if prev["version"] != body.to:
            raise HTTPException(409, f"a rollback restores {prev['version']}, not {body.to}")
        if not (Path(prev["path"]) / "model.json").exists():
            raise HTTPException(409, f"{prev['version']}'s folder ({prev['path']}) is not on this server")
        if not cases.set_production(prev["version"], user.sub, replaced="rolled_back"):
            raise HTTPException(409, "the registry changed; reload and try again")
        cases.audit(f"model:{prev['version']}", "model_rolled_back", by=user.sub, previous=prod["version"])
        return {"production": prev["version"], "previous": prod["version"]}

    @app.get("/alerts/format")
    def alerts_format(user: User = Depends(require("viewer"))):
        limits = {"max_incidents": INCIDENTS_A_FILE, "files_a_day": UPLOADS_A_DAY} \
            if user.sub == GUEST or user.role == "uploader" else {}
        return limits | {"max_rows": MAX_ROWS, "max_bytes": MAX_UPLOAD, "required": REQUIRED, "template": TEMPLATE,
                "kept_as_typed": sorted(STRING_COLS - set(LABEL_COLS))}

    @app.get("/alerts/grades")
    def own_grades(user: User = Depends(require("uploader"))):
        """How many of their incidents the user has graded, how the model's own grades compare with these, and which to grade
        next. The app picks them at random: from harmless ones alone the model would learn to miss attacks
        (scripts/new_customer.py)."""
        org, few = own_org(user), LEARN_AT[0]
        graded = cases.own_grades(org)
        rest = sorted(set(cases.incidents(org)) - set(graded), key=lambda case: hashlib.sha256(case.encode()).digest())
        return {"graded": len(graded), "steps": LEARN_AT, "agreement": cases.agreement(org),
                "next": rest[:few - len(graded) % few] if len(graded) < LEARN_AT[-1] else []}

    @app.post("/alerts")
    async def upload(request: Request, user: User = Depends(require("uploader"))):
        """Alerts for the uploader's own organisation: a CSV or Microsoft Defender's JSON (see triagecrew.ingest)."""
        body = await request.body()  # nothing below waits, so two uploads at once cannot both pass the daily limit
        limited = user.role == "uploader"
        if limited and cases.uploads_since(user.sub, time.time() - 86400) >= UPLOADS_A_DAY:
            raise HTTPException(429, f"at most {UPLOADS_A_DAY} files a day; try again tomorrow")
        org = cases.tenant_org(user.sub)
        try:
            df = parse_upload(body, org)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        if limited and df["IncidentId"].n_unique() > INCIDENTS_A_FILE:
            raise HTTPException(422, f"at most {INCIDENTS_A_FILE} incidents per file")
        grades = grades_in(body)
        keys, decided = save(cases, df, org, user.sub, user.role, grades)
        cases.audit(f"upload:{org}", "uploaded", owner=user.sub, rows=df.height, incidents=len(keys), graded=len(grades))
        return {"org_id": org, "rows": df.height, "incidents": [k[1] for k in keys], "decided": decided,
                "graded": Counter(grades.values()),
                "typed": {f"{org}:{number}": typed for number, typed in typed_ids(body).items()},
                "names": typed_names(body)}

    return app


def from_env(worker: dict | None = None) -> FastAPI:
    check_key(os.environ.get("TRIAGECREW_JWT_KEY"))  # refuse to start without a strong key
    home = Path(os.environ.get("TRIAGECREW_HOME", "data/crew"))
    home.mkdir(parents=True, exist_ok=True)
    cases = CaseStore(os.environ.get("DATABASE_URL") or home / "cases.db")
    # decisions resume at the approval step, which needs no LLM, guard, evidence or model
    graph = build_crew(None, cases, None, None, None, os.environ.get("DATABASE_URL") or home / "checkpoints.db")
    @lru_cache(maxsize=4)  # one per version: a version's bundle never changes
    def reference(path: str) -> dict | None:
        f = Path(path) / "drift_reference.json"
        return json.loads(f.read_text()) if f.exists() else None
    return create_app(cases, graph, worker=worker, drift_reference=lambda model: reference(model["path"]))
