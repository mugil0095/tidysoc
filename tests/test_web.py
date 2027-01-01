from pathlib import Path

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.middleware.sessions import SessionMiddleware

from triagecrew import web

KEY = "k" * 40


@pytest.fixture
def site(tmp_path, monkeypatch):
    """The web app with a made-up build, and a way to be signed in as somebody (Hugging Face is not reachable here)."""
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<html>TidySOC</html>")
    (tmp_path / "assets" / "app-1.js").write_text("1")
    monkeypatch.setattr(web, "BUILD", tmp_path)
    for name in ("SYSTEM", "PUBLIC_DEMO", "TRIAGECREW_DEFAULT_ROLE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TRIAGECREW_JWT_KEY", KEY)
    monkeypatch.setenv("SPACE_AUTHOR_NAME", "Mugil3007")
    monkeypatch.setenv("TRIAGECREW_ROLES", "alice:approver, bob:viewer")
    app = FastAPI()

    @app.get("/as/{name}")
    def sign_in_as(name: str, request: web.Request, expires: float = 9e9):
        request.session["oauth_info"] = {"userinfo": {"preferred_username": name}, "expires_at": expires}
    web.attach(app)
    app.add_middleware(SessionMiddleware, secret_key="s")
    return TestClient(app)


def claims(session):
    return jwt.decode(session["token"], KEY, algorithms=["HS256"])


@pytest.mark.parametrize("name, role", [("Mugil3007", "admin"), ("Alice", "approver"), ("bob", "viewer"),
                                        ("carol", "uploader")])  # nobody named carol: a stranger
def test_who_you_are_decides_the_role(site, name, role):
    site.get(f"/as/{name}")
    s = site.get("/session").json()
    assert (s["name"], s["role"]) == (name, role)
    assert claims(s)["role"] == role and claims(s)["sub"] == name.casefold()


def test_a_visitor_gets_a_read_only_token_only_in_the_public_demo(site, monkeypatch):
    assert site.get("/session").json() == {"name": None, "role": None, "token": None, "can_sign_in": False}
    monkeypatch.setenv("PUBLIC_DEMO", "1")
    s = site.get("/session").json()
    assert s["name"] is None and claims(s)["role"] == "viewer"
    assert claims(s)["sub"] == "public:guest"  # ":" is never in a Hugging Face user name


def test_an_expired_sign_in_no_longer_counts(site):
    site.get("/as/alice?expires=1")
    assert site.get("/session").json()["name"] is None


def test_tokens_are_never_cached_and_pages_always_fresh(site):
    assert site.get("/session").headers["cache-control"] == "no-store"
    page = site.get("/")
    assert "TidySOC" in page.text and page.headers["cache-control"] == "no-cache"
    assert "immutable" in site.get("/assets/app-1.js").headers["cache-control"]


def test_signing_out_removes_the_names_that_the_browser_kept(site):
    assert site.get("/logout").headers["clear-site-data"] == '"storage"'
    assert not any("clear-site-data" in site.get(path).headers for path in ("/", "/session"))


def test_only_hugging_face_may_frame_the_page_and_only_our_scripts_run(site):
    for path in ("/", "/session"):
        h = site.get(path).headers
        assert "frame-ancestors 'self' https://huggingface.co" in h["content-security-policy"]
        assert "default-src 'self'" in h["content-security-policy"] and h["x-content-type-options"] == "nosniff"
    assert "default-src" not in site.get("/gradio/").headers["content-security-policy"]  # Gradio's page has inline scripts


def test_a_shared_link_shows_a_picture_that_the_build_contains():
    import re

    page = Path("web/index.html").read_text(encoding="utf-8")
    picture = re.search(r'property="og:image" content="https://[^/"]+/(assets/[^"]+)"', page)
    assert picture and (Path("web/public") / picture[1]).stat().st_size > 10_000  # built into web_dist/assets
    assert 'property="og:title"' in page and 'property="og:description"' in page


def test_without_a_build_the_page_says_how_to_make_one(site, monkeypatch, tmp_path):
    monkeypatch.setattr(web, "BUILD", tmp_path / "missing")
    app = FastAPI()
    web.attach(app)
    r = TestClient(app).get("/")
    assert r.status_code == 503 and "npm run build" in r.text


def test_on_a_space_gradio_is_mounted_because_zerogpu_starts_nothing_else(site, monkeypatch):
    """Without it the Space dies with "No @spaces.GPU function detected during startup" (live, 2026-12-19)."""
    import gradio as gr
    import gradio.oauth

    calls, mount = [], gr.mount_gradio_app
    monkeypatch.setattr(gr, "mount_gradio_app", lambda *a, **kw: calls.append(kw) or mount(*a, **kw))  # spaces patches it
    monkeypatch.setattr(gradio.oauth, "attach_oauth", lambda app: None)  # needs the Space's own settings
    monkeypatch.setenv("SYSTEM", "spaces")
    app = FastAPI()
    web.attach(app)
    client = TestClient(app)
    assert len(calls) == 1 and client.get("/gradio/").status_code == 200
    assert "TidySOC" in client.get("/").text and client.get("/session").json()["can_sign_in"]
    files = {"files": ("a.csv", b"x" * 2000)}
    assert client.post("/gradio/gradio_api/upload", files=files).status_code == 413  # nobody may leave files there
