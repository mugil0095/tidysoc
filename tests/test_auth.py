import time

import jwt
import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from triagecrew.api.auth import User, check_key, issue_token, require

KEY = "k" * 40


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("TRIAGECREW_JWT_KEY", KEY)
    app = FastAPI()

    @app.get("/approve")
    def approve(user: User = Depends(require("approver"))):
        return {"sub": user.sub, "role": user.role}

    return TestClient(app)


def _h(token):
    return {"Authorization": f"Bearer {token}"}


def test_enough_role_passes_and_higher_role_too(client):
    assert client.get("/approve", headers=_h(issue_token("alice", "approver", 5, KEY))).json() == \
        {"sub": "alice", "role": "approver"}
    assert client.get("/approve", headers=_h(issue_token("root", "admin", 5, KEY))).status_code == 200


def test_low_role_is_forbidden(client):
    assert client.get("/approve", headers=_h(issue_token("bob", "analyst", 5, KEY))).status_code == 403


@pytest.mark.parametrize("headers", [
    {},
    {"Authorization": "Bearer not-a-jwt"},
    {"Authorization": "Bearer " + issue_token("eve", "admin", 5, "x" * 40)},  # wrong key
    {"Authorization": "Bearer " + jwt.encode({"sub": "eve", "role": "admin", "exp": time.time() - 5}, KEY, "HS256")},
    {"Authorization": "Bearer " + jwt.encode({"sub": "eve", "role": "root", "exp": time.time() + 60}, KEY, "HS256")},
    {"Authorization": "Bearer " + jwt.encode({"sub": "eve", "role": "admin"}, KEY, "HS256")},  # no expiry
])
def test_bad_tokens_are_unauthorized(client, headers):
    assert client.get("/approve", headers=headers).status_code == 401


def test_short_or_missing_key_is_refused():
    with pytest.raises(ValueError):
        check_key("short")
    with pytest.raises(ValueError):
        check_key(None)
