from fastapi.testclient import TestClient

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
