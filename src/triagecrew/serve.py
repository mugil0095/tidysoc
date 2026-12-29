"""Everything on one port, for single-port hosts (Hugging Face Space, the Compose `app` service):
the API at /api, the web app at /, and the worker as a background thread once the GUIDE evidence is present.

  python -m triagecrew.serve          # PORT (default 7860)
"""

import os
import threading
import traceback
from pathlib import Path

import uvicorn
from fastapi import FastAPI

from triagecrew import web, worker
from triagecrew.api.app import from_env
from triagecrew.crew.store import DB_ERRORS, CaseStore

EVIDENCE = Path("data/processed/evidence_live.parquet")
WORKER = {"stage": "starting", "error": None}  # shown by /api/healthz (stage) and /api/status (both)


def build_app() -> FastAPI:
    root = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    root.mount("/api", from_env(worker=WORKER))  # creates the tables and checkpoints before any thread starts
    web.attach(root)
    return root


def keep_trying(step, stop: threading.Event, failed=lambda e: None, on=Exception):
    """What step() returns; it runs again after a growing wait while it ends in an error (`on`), as nobody may be there
    to restart the app. None if stopped."""
    wait = 0
    while not stop.is_set():
        try:
            return step()
        except on as e:
            traceback.print_exc()
            failed(e)
            wait = min(wait * 4, worker.RETRY_MAX_S) or worker.RETRY_S
            stop.wait(wait)


def background(stop: threading.Event) -> None:
    db = os.environ.get("DATABASE_URL") or Path(os.environ.get("TRIAGECREW_HOME", "data/crew")) / "cases.db"
    missing = not EVIDENCE.exists()  # asked once: a download that broke off may have left it without the other files
    replaying = False

    def feed() -> None:  # test incidents, slowly; those already queued are skipped
        from triagecrew.replay import replay

        replay(CaseStore(db), EVIDENCE, speed=float(os.environ.get("REPLAY_SPEED", "0.05")),
               limit=int(os.environ["REPLAY_LIMIT"]))

    def work() -> None:
        nonlocal replaying
        repo = os.environ.get("HF_DATA_REPO")
        if repo and missing:
            WORKER["stage"] = "downloading data"
            from huggingface_hub import snapshot_download

            snapshot_download(repo, repo_type="dataset", local_dir="data")
        if not EVIDENCE.exists():
            WORKER["stage"] = "no data"
            print("no GUIDE evidence: web app and API only, no worker", flush=True)
            return
        if os.environ.get("REPLAY_LIMIT") and not replaying:
            threading.Thread(target=keep_trying, daemon=True, args=(feed, stop)).start()
            replaying = True
        from triagecrew.ingest import restore

        restore(CaseStore(db))  # uploaded alerts back on this disk (a restarted Space starts empty)
        WORKER["stage"] = "loading models"
        try:
            cases, model, crew, shadow = worker.build_worker()
        except worker.ModelLoadError as e:  # the ModelLoadFailed alert reads this; run() reports only later failures
            WORKER["model_error"] = str(e)
            raise
        WORKER.update(stage="running", error=None)
        worker.run(cases, model, crew, stop, status=WORKER, shadow=shadow)
        WORKER["stage"] = "stopped"

    def failed(e: Exception) -> None:
        # a database error's text can name the host and user, and the demo's visitors see the status
        why = f"{type(e).__name__} (details in the log)" if isinstance(e, DB_ERRORS) else f"{type(e).__name__}: {e}"
        WORKER.update(stage="failed", error=why[:500])

    keep_trying(work, stop, failed)


def main() -> None:
    stop = threading.Event()
    app = keep_trying(build_app, stop, on=DB_ERRORS)
    threading.Thread(target=background, args=(stop,), daemon=True, name="worker").start()
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
    stop.set()


if __name__ == "__main__":
    main()
