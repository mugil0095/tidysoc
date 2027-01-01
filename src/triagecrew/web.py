"""The TidySOC web app: the built pages (source in web/) and who is using them.

Who you are: your Hugging Face sign-in (the Space owner is admin, TRIAGECREW_ROLES names others, everyone else is an
uploader), else with PUBLIC_DEMO a read-only guest. The page gets a one-hour API token for that person and keeps it in
memory. It is sent as a header, so another site cannot act through the sign-in cookie. A pasted token works too.
"""

import os
import time
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from triagecrew.api.app import GUEST
from triagecrew.api.auth import issue_token

BUILD = Path(__file__).parent / "web_dist"  # written by `npm run build` in web/


def role_for(username: str) -> str:
    name = username.strip().casefold()
    if name == os.environ.get("SPACE_AUTHOR_NAME", "").casefold():  # set by Hugging Face: the Space's owner
        return "admin"
    pairs = (p.split(":", 1) for p in os.environ.get("TRIAGECREW_ROLES", "").split(",") if ":" in p)
    roles = {u.strip().casefold(): r.strip() for u, r in pairs}
    return roles.get(name, os.environ.get("TRIAGECREW_DEFAULT_ROLE", "uploader"))


def signed_in(request: Request) -> str | None:
    """The Hugging Face user name in the signed session cookie, if the sign-in is still valid."""
    info = (request.scope.get("session") or {}).get("oauth_info") or {}
    if info.get("expires_at") is not None and info["expires_at"] < time.time():
        return None
    return (info.get("userinfo") or {}).get("preferred_username")


# only Hugging Face may show the app in a frame: the sign-in cookie works there, so another site could trick clicks
FRAMES = "frame-ancestors 'self' https://huggingface.co"
CSP = f"default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; {FRAMES}"


class Hashed(StaticFiles):
    """Built files carry a hash of their content in the name, so a browser may keep them for good."""

    def file_response(self, *args, **kw) -> Response:
        r = super().file_response(*args, **kw)
        r.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return r


def attach(app: FastAPI) -> None:
    on_space = os.environ.get("SYSTEM") == "spaces"
    if on_space:  # /login/huggingface, /login/callback, /logout and the signed cookie; elsewhere Gradio fakes them
        import gradio as gr
        from gradio.oauth import attach_oauth

        attach_oauth(app)
        with gr.Blocks() as page:
            gr.Markdown("TidySOC is at [the main page](/).")
        # ZeroGPU looks for its GPU function when Gradio mounts an app, and stops a Space where that never happens
        gr.mount_gradio_app(app, page, path="/gradio", ssr_mode=False, max_file_size=1)

    @app.middleware("http")
    async def browser_rules(request: Request, call_next):
        r = await call_next(request)
        # Gradio's own page needs inline scripts
        r.headers["Content-Security-Policy"] = FRAMES if request.url.path.startswith("/gradio") else CSP
        r.headers["X-Content-Type-Options"] = "nosniff"
        if request.url.path == "/logout":  # the page keeps the names in this person's files: web/src/words.ts
            r.headers["Clear-Site-Data"] = '"storage"'
        return r

    @app.get("/session")
    def session(request: Request):
        name, key = signed_in(request), os.environ.get("TRIAGECREW_JWT_KEY")
        role = role_for(name) if name else "viewer" if os.environ.get("PUBLIC_DEMO") == "1" else None
        token = issue_token(name or GUEST, role, 60, key) if role and key else None
        return JSONResponse({"name": name, "role": role, "token": token, "can_sign_in": on_space},
                            headers={"Cache-Control": "no-store"})

    if not (BUILD / "index.html").exists():
        @app.get("/")
        def not_built():
            return HTMLResponse("<html>The web pages are not built: run <code>npm ci && npm run build</code> in "
                                "<code>web/</code>. The API is at /api.</html>", 503)
        return

    @app.get("/")
    def index():  # no-cache: always ask, so a new release shows at once
        return FileResponse(BUILD / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/assets", Hashed(directory=BUILD / "assets"))
