import json

import pytest
from fastapi.testclient import TestClient

from tests.fakes import FakeStore
from tests.test_crew_graph import CASE, CONTAIN, FINISH, KEY, TP
from triagecrew.api.app import create_app
from triagecrew.api.auth import issue_token
from triagecrew.crew.graph import run_case

JWT = "j" * 40


def tok(sub, role):
    return {"Authorization": "Bearer " + issue_token(sub, role, 5, JWT)}


@pytest.fixture
def api(env, monkeypatch):
    monkeypatch.setenv("TRIAGECREW_JWT_KEY", JWT)

    def make(devices=1, per_minute=30):
        graph, cases, _ = env([FINISH, TP, CONTAIN], store=FakeStore(devices=devices))
        assert run_case(graph, cases, KEY) == "awaiting_approval"
        return TestClient(create_app(cases, graph, decisions_per_minute=per_minute)), cases
    return make


def test_health_needs_no_token(api):
    client, _ = api()
    assert client.get("/healthz").json() == {"ok": True}


def test_viewer_reads_cases_but_cannot_decide(api):
    client, cases = api()
    assert [c["case_id"] for c in client.get("/cases", headers=tok("v", "viewer")).json()] == [CASE]
    detail = client.get(f"/cases/{CASE}", headers=tok("v", "viewer")).json()
    assert detail["proposal"]["action"] == "contain_account" and detail["audit"]
    assert client.post(f"/cases/{CASE}/decision", json={"approve": True}, headers=tok("v", "viewer")).status_code == 403
    assert cases.actions(CASE) == []


def test_approver_identity_comes_from_the_token(api):
    client, cases = api(devices=5)  # needs two people
    for _ in range(2):  # same subject, two different tokens
        r = client.post(f"/cases/{CASE}/decision", json={"approve": True}, headers=tok("Alice", "approver"))
        assert r.json()["status"] == "awaiting_approval"
    r = client.post(f"/cases/{CASE}/decision", json={"approve": True}, headers=tok("bob", "approver"))
    assert r.json()["status"] == "actioned"
    assert {a["approver"] for a in cases.approvals(CASE)} == {"alice", "bob"}


def test_decision_on_a_closed_case_is_refused_and_audited(api):
    client, cases = api()
    client.post(f"/cases/{CASE}/decision", json={"approve": False}, headers=tok("alice", "approver"))
    r = client.post(f"/cases/{CASE}/decision", json={"approve": True}, headers=tok("bob", "approver"))
    assert r.status_code == 409 and cases.actions(CASE) == []
    assert cases.audit_log(CASE)[-1]["event"] == "decision_ignored"


def test_unknown_case_bad_ids_and_big_bodies(api):
    client, _ = api()
    h = tok("root", "admin")
    assert client.get("/cases/9:9", headers=h).status_code == 404
    assert client.get("/cases/drop table", headers=h).status_code in (404, 422)
    assert client.post("/incidents", json={"org_id": "1; --", "incident_id": "2"}, headers=h).status_code == 422
    assert client.post("/incidents", content=json.dumps({"org_id": "1", "incident_id": "2", "x": "a" * 20_000}),
                       headers=h | {"Content-Type": "application/json"}).status_code == 413


def test_admin_enqueues_once_and_analyst_cannot(api):
    client, cases = api()
    body = {"org_id": "7", "incident_id": "8"}
    assert client.post("/incidents", json=body, headers=tok("a", "analyst")).status_code == 403
    j1 = client.post("/incidents", json=body, headers=tok("root", "admin")).json()["job_id"]
    assert client.post("/incidents", json=body, headers=tok("root", "admin")).json()["job_id"] == j1
    assert len(cases.jobs()) == 1


def test_spot_check_by_analyst(api):
    client, cases = api()
    cases.add_spot_check("5:6")
    assert [c["case_id"] for c in client.get("/spot-checks", headers=tok("carol", "analyst")).json()] == ["5:6"]
    assert client.post("/spot-checks/5:6", json={"grade": "Nope"}, headers=tok("carol", "analyst")).status_code == 422
    assert client.post("/spot-checks/5:6", json={"grade": "FalsePositive"}, headers=tok("carol", "analyst")).json() == {"ok": True}
    assert client.post("/spot-checks/5:6", json={"grade": "TruePositive"}, headers=tok("carol", "analyst")).status_code == 409
    assert cases.spot_checks(open_only=False)[0]["analyst"] == "carol"


def test_decisions_are_rate_limited_per_person(api):
    client, _ = api(per_minute=2)
    codes = [client.post(f"/cases/{CASE}/decision", json={"approve": False}, headers=tok("alice", "approver")).status_code
             for _ in range(3)]
    assert codes[-1] == 429


def test_health_shows_worker_stage_and_status_needs_login(env, monkeypatch):
    monkeypatch.setenv("TRIAGECREW_JWT_KEY", JWT)
    graph, cases, _ = env([])
    cases.enqueue(("1", "2"), "replay")
    worker = {"stage": "failed", "error": "RuntimeError: boom"}
    client = TestClient(create_app(cases, graph, worker=worker))
    assert client.get("/healthz").json() == {"ok": True, "worker": "failed"}  # no error text in public
    assert client.get("/status").status_code == 401
    st = client.get("/status", headers=tok("v", "viewer")).json()
    assert st["worker"] == worker and st["jobs"] == {"queued": 1} and st["cases"] == {}
