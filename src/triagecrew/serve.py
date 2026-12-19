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

from triagecrew import web
from triagecrew.api.app import from_env
from triagecrew.crew.store import CaseStore

EVIDENCE = Path("data/processed/evidence_live.parquet")
WORKER = {"stage": "starting", "error": None}  # shown by /api/healthz (stage) and /api/status (both)


def build_app() -> FastAPI:
    root = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    root.mount("/api", from_env(worker=WORKER))  # creates the tables and checkpoints before any thread starts
    web.attach(root)
    return root


def background(stop: threading.Event) -> None:
    try:
        repo = os.environ.get("HF_DATA_REPO")
        if repo and not EVIDENCE.exists():
            WORKER["stage"] = "downloading data"
            from huggingface_hub import snapshot_download

            snapshot_download(repo, repo_type="dataset", local_dir="data")
        if not EVIDENCE.exists():
            WORKER["stage"] = "no data"
            print("no GUIDE evidence: web app and API only, no worker", flush=True)
            return
        db = os.environ.get("DATABASE_URL") or Path(os.environ.get("TRIAGECREW_HOME", "data/crew")) / "cases.db"
        if os.environ.get("REPLAY_LIMIT"):  # feed test incidents slowly; already-queued ones are skipped
            from triagecrew.replay import replay

            threading.Thread(target=replay, daemon=True, args=(CaseStore(db), EVIDENCE),
                             kwargs={"speed": float(os.environ.get("REPLAY_SPEED", "0.05")),
                                     "limit": int(os.environ["REPLAY_LIMIT"])}).start()
        from triagecrew.ingest import restore
        from triagecrew.worker import ModelLoadError, build_worker, run

        restore(CaseStore(db))  # uploaded alerts back on this disk (a restarted Space starts empty)
        WORKER["stage"] = "loading models"
        try:
            cases, model, crew, shadow = build_worker()
        except ModelLoadError as e:  # the ModelLoadFailed alert reads this; run() reports only later failures
            WORKER["model_error"] = str(e)
            raise
        WORKER["stage"] = "running"
        run(cases, model, crew, stop, status=WORKER, shadow=shadow)
        WORKER["stage"] = "stopped"
    except Exception as e:
        WORKER.update(stage="failed", error=f"{type(e).__name__}: {e}"[:500])
        # shortcut: a dead worker shows only in the log and a growing queue; add a health flag if this bites
        traceback.print_exc()


def main() -> None:
    app = build_app()
    stop = threading.Event()
    threading.Thread(target=background, args=(stop,), daemon=True, name="worker").start()
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
    stop.set()


if __name__ == "__main__":
    main()
