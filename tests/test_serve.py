import threading

from fastapi.testclient import TestClient

from triagecrew import serve
from triagecrew.crew.store import CaseStore
from triagecrew.ingest import MAX_BYTES
from triagecrew.serve import build_app


def test_one_port_serves_api_and_console(tmp_path, monkeypatch):
    monkeypatch.setenv("TRIAGECREW_JWT_KEY", "k" * 40)
    monkeypatch.setenv("TRIAGECREW_HOME", str(tmp_path))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("GRADIO_SSR_MODE", "true")  # as on Hugging Face Spaces
    client = TestClient(build_app())
    assert client.get("/api/healthz").json() == {"ok": True, "worker": "starting"}  # no background thread in tests
    assert client.get("/api/cases").status_code == 401
    page = client.get("/")
    assert page.status_code == 200 and "<html" in page.text.lower()


def test_the_console_refuses_a_file_over_the_upload_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("TRIAGECREW_JWT_KEY", "k" * 40)
    monkeypatch.setenv("TRIAGECREW_HOME", str(tmp_path))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    client = TestClient(build_app())

    def send(size):
        return client.post("/gradio_api/upload", files={"files": ("a.csv", b"x" * size)}).status_code
    assert send(1000) == 200 and send(MAX_BYTES + 1000) == 413


def worker_after_start(tmp_path, monkeypatch, build):
    """WORKER after the background thread ran with `build` in place of build_worker."""
    (tmp_path / "evidence.parquet").touch()
    monkeypatch.setattr(serve, "EVIDENCE", tmp_path / "evidence.parquet")
    monkeypatch.setattr(serve, "WORKER", {"stage": "starting", "error": None})
    monkeypatch.setenv("TRIAGECREW_HOME", str(tmp_path))
    for name in ("DATABASE_URL", "HF_DATA_REPO", "REPLAY_LIMIT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("triagecrew.ingest.UPLOADS", tmp_path / "uploads")
    monkeypatch.setattr("triagecrew.worker.build_worker", build)
    serve.background(threading.Event())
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
