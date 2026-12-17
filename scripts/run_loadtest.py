"""Measures (1) worker fast-path throughput on replayed GUIDE test incidents with the real Phase 1 scorer and
(2) API latency under Locust. No LLM calls: crew-routed incidents are counted, not investigated (free quota).

  python scripts/run_loadtest.py --incidents 2000 --users 20 --seconds 60
"""

import argparse
import csv
import json
import os
import random
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx

from triagecrew.api.auth import issue_token
from triagecrew.crew.cli import _model_info
from triagecrew.crew.store import CaseStore
from triagecrew.replay import replay
from triagecrew.worker import process

HOME = Path("data/loadtest")
PORT = 8765


def fast_path(n: int) -> dict:
    cases = CaseStore(HOME / "cases.db")
    replay(cases, Path("data/processed/evidence_live.parquet"), limit=n)
    info = _model_info()
    job = cases.claim_job("warm")
    first = info(tuple(job["case_key"].split(":")))  # loads SHAP once; not timed
    cases.defer_job(job["job_id"], "warm-up", delay_s=0)
    rng, routed, t0, per = random.Random(0), {"fast_path": 0, "crew": 0}, time.perf_counter(), []
    while (job := cases.claim_job("w")):
        t = time.perf_counter()
        i = info(tuple(job["case_key"].split(":")), features=True)  # as the worker scores (features for drift)
        routed[i["route"]] += 1
        if i["route"] == "fast_path":
            process(job, cases, lambda k, i=i, **_: i, None, rng)
        else:
            cases.finish_job(job["job_id"], "skipped", "crew_not_run_in_load_test")
        per.append(time.perf_counter() - t)
    wall = time.perf_counter() - t0
    per.sort()
    del first
    return {"incidents": len(per), "routed": routed, "seconds": round(wall, 1),
            "incidents_per_s": round(len(per) / wall, 1), "per_incident_ms_p50": round(1000 * per[len(per) // 2], 1),
            "per_incident_ms_p95": round(1000 * per[int(len(per) * 0.95)], 1),
            "spot_checks": len(cases.spot_checks())}


def api_load(users: int, seconds: int) -> dict:
    key = secrets.token_urlsafe(48)  # throwaway key for this run only
    env = os.environ | {"TRIAGECREW_JWT_KEY": key, "TRIAGECREW_HOME": str(HOME),
                        "TOKEN_VIEWER": issue_token("load-viewer", "viewer", 60, key),
                        "TOKEN_ADMIN": issue_token("load-admin", "admin", 60, key)}
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "--factory", "triagecrew.api.app:from_env",
                            "--port", str(PORT), "--log-level", "warning"], env=env)
    try:
        for _ in range(60):
            try:
                if httpx.get(f"http://127.0.0.1:{PORT}/healthz").status_code == 200:
                    break
            except httpx.TransportError:
                time.sleep(1)
        subprocess.run([sys.executable, "-m", "locust", "-f", "loadtest/locustfile.py", "--headless", "-u", str(users),
                        "-r", str(max(1, users // 4)), "-t", f"{seconds}s", "--host", f"http://127.0.0.1:{PORT}",
                        "--csv", str(HOME / "locust"), "--only-summary"], env=env, check=False)
    finally:
        api.terminate()
        api.wait(30)
    rows = {r["Name"]: r for r in csv.DictReader(open(HOME / "locust_stats.csv"))}
    pick = lambda r: {"requests": int(r["Request Count"]), "failures": int(r["Failure Count"]),  # noqa: E731
                      "p50_ms": float(r["50%"]), "p95_ms": float(r["95%"]), "rps": round(float(r["Requests/s"]), 1)}
    return {"users": users, "seconds": seconds, "backend": "SQLite, 1 Uvicorn worker",
            "all": pick(rows.pop("Aggregated")), "endpoints": {k: pick(v) for k, v in rows.items()}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--incidents", type=int, default=2000)
    ap.add_argument("--users", type=int, default=20)
    ap.add_argument("--seconds", type=int, default=60)
    a = ap.parse_args()
    shutil.rmtree(HOME, ignore_errors=True)
    HOME.mkdir(parents=True)
    out = {"fast_path_worker": fast_path(a.incidents), "api": api_load(a.users, a.seconds),
           "machine": "developer laptop (Windows 11, 14 GB RAM)"}
    Path("results/phase3").mkdir(parents=True, exist_ok=True)
    Path("results/phase3/load.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
