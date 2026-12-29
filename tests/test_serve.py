import sqlite3
import threading

import psycopg
import pytest
from fastapi.testclient import TestClient

from triagecrew import serve
from triagecrew.crew.store import CaseStore
from triagecrew.serve import build_app


def test_one_port_serves_the_api_and_the_web_app(tmp_path, monkeypatch):
    monkeypatch.setenv("TRIAGECREW_JWT_KEY", "k" * 40)
    monkeypatch.setenv("TRIAGECREW_HOME", str(tmp_path))
    for name in ("DATABASE_URL", "PUBLIC_DEMO", "SYSTEM"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "web" / "assets").mkdir(parents=True)
    (tmp_path / "web" / "index.html").write_text("<html>TidySOC</html>")
    monkeypatch.setattr("triagecrew.web.BUILD", tmp_path / "web")
    client = TestClient(build_app())
    assert client.get("/api/healthz").json() == {"ok": True, "worker": "starting"}  # no background thread in tests
    assert client.get("/api/cases").status_code == 401 and client.get("/session").json()["token"] is None
    assert "TidySOC" in client.get("/").text


class Waits(threading.Event):
    """A stop event that takes no time: it notes each wait and what the status said, and is set at the `last` one."""

    def __init__(self, last: int = 1):
        super().__init__()
        self.last, self.seen = last, []

    def wait(self, timeout=None):
        self.seen.append((timeout, serve.WORKER["stage"], serve.WORKER["error"]))
        if len(self.seen) == self.last:
            self.set()
        return self.is_set()


def worker_after_start(tmp_path, monkeypatch, build, stop=None, **env):
    """WORKER after the background thread ran with `build` in place of build_worker."""
    if "HF_DATA_REPO" not in env:
        (tmp_path / "evidence.parquet").touch()
    monkeypatch.setattr(serve, "EVIDENCE", tmp_path / "evidence.parquet")
    monkeypatch.setattr(serve, "WORKER", {"stage": "starting", "error": None})
    monkeypatch.setenv("TRIAGECREW_HOME", str(tmp_path))
    for name in ("DATABASE_URL", "HF_DATA_REPO", "REPLAY_LIMIT"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr("triagecrew.ingest.UPLOADS", tmp_path / "uploads")
    monkeypatch.setattr("triagecrew.worker.build_worker", build)
    serve.background(stop or Waits())
    return serve.WORKER


def test_a_production_model_that_cannot_load_at_start_is_a_model_error(tmp_path, monkeypatch):
    from triagecrew.worker import ProductionModel

    def build():
        cases = CaseStore(tmp_path / "cases.db")
        cases.register_model("v1", "models/v1", {}, stage="production")

        def load(path):
            raise RuntimeError("model scores differ from training")
        return ProductionModel(cases, load)
    w = worker_after_start(tmp_path, monkeypatch, build)
    assert w["stage"] == "failed" and "scores differ" in w["error"]
    assert w["model_error"] == "could not load v1: RuntimeError: model scores differ from training"


def test_another_start_failure_is_not_a_model_error(tmp_path, monkeypatch):
    def build():
        raise RuntimeError("guard model download failed")
    w = worker_after_start(tmp_path, monkeypatch, build)
    assert w["stage"] == "failed" and "guard model" in w["error"] and not w.get("model_error")


NOTHING = (None,) * 4  # what build_worker returns, for a run() that does not look at it


def test_a_worker_that_cannot_start_tries_again_and_keeps_the_database_address_to_itself(tmp_path, monkeypatch):
    starts, running, stop = [], [], Waits(9)

    def build():
        starts.append(1)
        if len(starts) < 4:
            raise psycopg.OperationalError('connection to server at "db.example" failed for user "owner"')
        return NOTHING
    monkeypatch.setattr("triagecrew.worker.run", lambda *a, **k: running.append(dict(serve.WORKER)))
    w = worker_after_start(tmp_path, monkeypatch, build, stop)
    away = ("failed", "OperationalError (details in the log)")  # the demo's visitors can read it
    assert stop.seen == [(5, *away), (20, *away), (80, *away)]
    assert running == [{"stage": "running", "error": None}] and w["stage"] == "stopped"


def test_the_replay_goes_on_after_a_database_error_and_is_started_only_once(tmp_path, monkeypatch):
    fed, starts, done = [], [], threading.Event()

    def replay(cases, path, speed, limit):
        fed.append(limit)
        if len(fed) == 1:
            raise sqlite3.OperationalError("database is locked")
        done.set()

    def build():
        assert done.wait(10)
        starts.append(1)
        if len(starts) == 1:
            raise RuntimeError("no network")
        return NOTHING
    monkeypatch.setattr("triagecrew.replay.replay", replay)
    monkeypatch.setattr("triagecrew.worker.run", lambda *a, **k: threading.Event().wait(.3))  # time for one too many
    w = worker_after_start(tmp_path, monkeypatch, build, Waits(9), REPLAY_LIMIT="7")
    assert fed == [7, 7] and len(starts) == 2 and w["stage"] == "stopped"


def test_a_download_that_broke_off_is_completed(tmp_path, monkeypatch):
    loads = []

    def snapshot_download(repo, **kw):
        loads.append(repo)
        serve.EVIDENCE.touch()  # this file came through, the next one did not
        if len(loads) == 1:
            raise OSError("connection reset")
    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    monkeypatch.setattr("triagecrew.worker.run", lambda *a, **k: None)
    w = worker_after_start(tmp_path, monkeypatch, lambda: NOTHING, Waits(9), HF_DATA_REPO="me/data")
    assert loads == ["me/data"] * 2 and w["stage"] == "stopped"


def test_the_app_waits_for_its_database_but_not_for_a_wrong_setting(monkeypatch):
    starts, served = [], []

    def build():
        starts.append(1)
        if len(starts) < 3:
            raise psycopg.OperationalError("the database is away")
        return "app"
    monkeypatch.setattr(serve, "build_app", build)
    monkeypatch.setattr(serve, "background", lambda stop: None)
    monkeypatch.setattr("triagecrew.worker.RETRY_S", 0)
    monkeypatch.setattr("uvicorn.run", lambda app, **k: served.append(app))
    serve.main()
    assert served == ["app"] and len(starts) == 3
    monkeypatch.setattr(serve, "build_app", lambda: int("no key"))
    with pytest.raises(ValueError):  # waiting would not help, and would hide it
        serve.main()
