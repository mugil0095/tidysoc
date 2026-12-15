"""HTTP API over the case store. The worker investigates; the API reads, queues and records human decisions.

  uvicorn --factory triagecrew.api.app:from_env
"""

import os
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from triagecrew.api.auth import User, check_key, require
from triagecrew.crew.graph import build_crew, case_summary, decide
from triagecrew.crew.store import CaseStore

MAX_BODY = 8 * 1024
CASE_ID = r"^\d{1,12}:\d{1,12}$"
DIGITS = r"^\d{1,12}$"


class Incident(BaseModel):
    model_config = ConfigDict(extra="forbid")
    org_id: str = Field(pattern=DIGITS)
    incident_id: str = Field(pattern=DIGITS)


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approve: bool


class SpotCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    grade: Literal["TruePositive", "BenignPositive", "FalsePositive"]


def create_app(cases: CaseStore, graph, decisions_per_minute: int = 30, worker: dict | None = None) -> FastAPI:
    """`worker`: a live dict {stage, error} kept by whoever runs the worker (serve.py), if any."""
    app = FastAPI(title="triagecrew", docs_url=None, redoc_url=None)
    recent: dict[str, deque] = defaultdict(deque)  # shortcut: per-process limiter; move to Postgres/Redis if >1 API replica

    @app.middleware("http")
    async def limit_body(request: Request, call_next):
        if int(request.headers.get("content-length") or 0) > MAX_BODY:
            return JSONResponse({"detail": "body too large"}, status_code=413)
        return await call_next(request)

    def rate_limited(user: User) -> None:
        q, now = recent[user.sub], time.monotonic()
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= decisions_per_minute:
            raise HTTPException(429, "too many decisions; wait a minute")
        q.append(now)

    def existing(case_id: str) -> dict:
        case = cases.get(case_id)
        if not case:
            raise HTTPException(404, "no such case")
        return case

    @app.get("/healthz")
    def healthz():  # public: the worker's stage only, never its error text
        return {"ok": True} | ({"worker": worker["stage"]} if worker is not None else {})

    @app.get("/status")
    def status(_: User = Depends(require("viewer"))):
        return {"worker": worker, "jobs": dict(Counter(j["status"] for j in cases.jobs())),
                "cases": dict(Counter(c["status"] for c in cases.list_cases()))}

    @app.post("/incidents")
    def submit(body: Incident, user: User = Depends(require("admin"))):
        job = cases.enqueue((body.org_id, body.incident_id), source=f"api:{user.sub}")
        return {"job_id": job}

    @app.get("/cases")
    def list_cases(status: str | None = None, _: User = Depends(require("viewer"))):
        return [{k: c[k] for k in ("case_id", "status", "reason", "approvers_needed", "updated_at")}
                for c in cases.list_cases(status)]

    @app.get("/cases/{case_id}")
    def get_case(case_id: str, _: User = Depends(require("viewer"))):
        existing(case_id)
        return case_summary(cases, case_id) | {"audit": cases.audit_log(case_id),
                                               "approvals": cases.approvals(case_id),
                                               "actions": cases.actions(case_id)}

    @app.post("/cases/{case_id}/decision")
    def decision(case_id: str, body: Decision, user: User = Depends(require("approver"))):
        rate_limited(user)
        before = existing(case_id)["status"]
        status = decide(graph, cases, case_id, user.sub, body.approve)  # audits an ignored decision itself
        if before != "awaiting_approval":
            raise HTTPException(409, f"case is {status}, not awaiting approval")
        return {"status": status}

    @app.get("/spot-checks")
    def spot_checks(_: User = Depends(require("analyst"))):
        return cases.spot_checks()

    @app.post("/spot-checks/{case_id}")
    def spot_check(case_id: str, body: SpotCheck, user: User = Depends(require("analyst"))):
        if not cases.record_spot_check(case_id, user.sub, body.grade):
            raise HTTPException(409, "no open spot-check for this case")
        cases.audit(case_id, "spot_check", analyst=user.sub, grade=body.grade)
        return {"ok": True}

    return app


def from_env(worker: dict | None = None) -> FastAPI:
    check_key(os.environ.get("TRIAGECREW_JWT_KEY"))  # refuse to start without a strong key
    home = Path(os.environ.get("TRIAGECREW_HOME", "data/crew"))
    home.mkdir(parents=True, exist_ok=True)
    cases = CaseStore(os.environ.get("DATABASE_URL") or home / "cases.db")
    # decisions resume at the approval step, which needs no LLM, guard, evidence or model
    graph = build_crew(None, cases, None, None, None, os.environ.get("DATABASE_URL") or home / "checkpoints.db")
    return create_app(cases, graph, worker=worker)
