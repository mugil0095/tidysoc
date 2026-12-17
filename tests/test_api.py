import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.fakes import FakeStore
from tests.test_crew_graph import CASE, CONTAIN, FINISH, KEY, TP
from triagecrew.api.app import create_app
from triagecrew.api.auth import issue_token
from triagecrew.crew.graph import run_case
from triagecrew.crew.store import CaseStore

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


CSV = (b"IncidentId,AlertId,Timestamp,DetectorId,Category,EntityType,EvidenceRole\n"
       b"INC-9,1,2024-06-04T06:05:15.000Z,7,InitialAccess,User,Impacted\n"
       b"INC-9,2,2024-06-04T06:06:15.000Z,7,InitialAccess,Ip,Related\n")


def test_analyst_uploads_alerts_into_their_own_org(api, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # upload files land under ./data/uploads
    client, cases = api()
    headers = tok("alice", "analyst") | {"Content-Type": "text/csv"}
    r = client.post("/alerts", content=CSV, headers=headers).json()
    org = cases.tenant_org("alice")
    assert r["org_id"] == org and r["rows"] == 2 and len(r["incidents"]) == 1
    assert [j["case_key"] for j in cases.jobs()] == [f"{org}:{r['incidents'][0]}"]
    assert (tmp_path / "data" / "uploads").glob("*.parquet")
    assert client.post("/alerts", content=CSV, headers=tok("v", "viewer") | {"Content-Type": "text/csv"}).status_code == 403
    bad = client.post("/alerts", content=b"IncidentId\n1\n", headers=headers)
    assert bad.status_code == 422 and "missing columns" in bad.json()["detail"]
    big = client.post("/alerts", content=b"x" * (2 * 1024 * 1024 + 1), headers=headers)
    assert big.status_code == 413


def test_other_peoples_uploaded_cases_are_hidden(api):
    client, cases = api()
    bob_org = cases.tenant_org("bob")
    cases.create(f"{bob_org}:5", str(bob_org), "5")
    cases.add_spot_check(f"{bob_org}:5")
    seen = lambda who, role: [c["case_id"] for c in client.get("/cases", headers=tok(who, role)).json()]  # noqa: E731
    assert f"{bob_org}:5" in seen("bob", "analyst") and f"{bob_org}:5" in seen("root", "admin")
    assert seen("alice", "approver") == [CASE]  # GUIDE cases stay visible to everyone
    assert client.get(f"/cases/{bob_org}:5", headers=tok("alice", "approver")).status_code == 404
    r = client.post(f"/cases/{bob_org}:5/decision", json={"approve": True}, headers=tok("alice", "approver"))
    assert r.status_code == 404
    assert client.get("/spot-checks", headers=tok("alice", "analyst")).json() == []
    assert client.post(f"/spot-checks/{bob_org}:5", json={"grade": "FalsePositive"},
                       headers=tok("alice", "analyst")).status_code == 404


def test_analyst_corrects_a_grade_and_can_correct_it_again(api):
    client, cases = api()
    url = f"/cases/{CASE}/grade"
    assert client.post(url, json={"grade": "TruePositive"}, headers=tok("v", "viewer")).status_code == 403
    assert client.post(url, json={"grade": "Nope"}, headers=tok("carol", "analyst")).status_code == 422
    assert client.post("/cases/9:9/grade", json={"grade": "TruePositive"},
                       headers=tok("carol", "analyst")).status_code == 404
    for g in ("FalsePositive", "TruePositive"):
        assert client.post(url, json={"grade": g}, headers=tok("carol", "analyst")).json() == {"ok": True}
    [latest] = cases.latest_labels()
    assert (latest["grade"], latest["analyst"], latest["role"], latest["source"]) == \
        ("TruePositive", "carol", "analyst", "correction")
    assert [lb["grade"] for lb in client.get(f"/cases/{CASE}", headers=tok("v", "viewer")).json()["labels"]] == \
        ["FalsePositive", "TruePositive"]
    assert cases.audit_log(CASE)[-1]["event"] == "graded"


def test_spot_check_grade_is_also_a_label(api):
    client, cases = api()
    cases.add_spot_check("5:6")
    client.post("/spot-checks/5:6", json={"grade": "FalsePositive"}, headers=tok("carol", "analyst"))
    assert [(r["case_id"], r["source"]) for r in cases.latest_labels()] == [("5:6", "spot_check")]


def test_nobody_grades_someone_elses_upload(api):
    client, cases = api()
    bob_org = cases.tenant_org("bob")
    cases.create(f"{bob_org}:5", str(bob_org), "5")
    assert client.post(f"/cases/{bob_org}:5/grade", json={"grade": "TruePositive"},
                       headers=tok("alice", "analyst")).status_code == 404
    assert cases.latest_labels() == []


def test_model_health_compares_recent_incidents_with_the_reference(env, monkeypatch):
    import numpy as np

    from triagecrew.drift import profile

    monkeypatch.setenv("TRIAGECREW_JWT_KEY", JWT)
    graph, cases, _ = env([])
    rng = np.random.default_rng(0)
    ref = profile(rng.poisson(3, (5000, 2)).astype(float), rng.choice(["TruePositive", "FalsePositive"], 5000),
                  ["n_alerts", "n_detectors"])
    for i in range(600):
        cases.add_scored(f"1:{i}", "TruePositive", 0.9, [float(rng.poisson(3)), float(rng.poisson(3))], "v1")
    cases.add_scored("1:9999", "TruePositive", 0.9, [0.0, 0.0, 0.0], "v0")  # another model's row: not compared
    cases.register_model("v1", "models/phase1", {}, stage="production")
    client = TestClient(create_app(cases, graph, drift_reference=lambda model: ref))
    assert client.get("/model/health").status_code == 401
    body = client.get("/model/health", headers=tok("v", "viewer")).json()
    assert body["n"] == 600 and body["pred_mix"] == {"TruePositive": 1.0} and body["level"] == "drift"
    assert body["model_version"] == "v1" and [d["n"] for d in body["daily"]] == [601]
    fresh = CaseStore(":memory:")
    assert TestClient(create_app(fresh, graph, drift_reference=lambda model: ref)).get(
        "/model/health", headers=tok("v", "viewer")).json() == {"available": False,
                                                                "detail": "no production model registered yet"}
    fresh.register_model("v1", "models/phase1", {}, stage="production")
    empty = TestClient(create_app(fresh, graph, drift_reference=lambda model: ref))  # nothing scored yet
    assert empty.get("/model/health", headers=tok("v", "viewer")).json()["level"] == "too_few"
    assert TestClient(create_app(cases, graph)).get("/model/health", headers=tok("v", "viewer")).json() == \
        {"available": False, "detail": "no drift reference for this model"}


def test_model_health_leaves_out_other_peoples_uploads(env, monkeypatch):
    from triagecrew.drift import profile

    monkeypatch.setenv("TRIAGECREW_JWT_KEY", JWT)
    graph, cases, _ = env([])
    ref = profile(np.zeros((10, 1)), ["TruePositive"] * 10, ["n_alerts"])
    bob_org = cases.tenant_org("bob")
    cases.add_scored("7:1", "BenignPositive", 0.1, [0.0], "v1")
    cases.add_scored(f"{bob_org}:5", "TruePositive", 0.9, [0.0], "v1")
    cases.register_model("v1", "models/phase1", {}, stage="production")
    client = TestClient(create_app(cases, graph, drift_reference=lambda model: ref))
    seen = {who: client.get("/model/health", headers=tok(who, role)).json()
            for who, role in (("public:guest", "viewer"), ("bob", "analyst"), ("root", "admin"))}
    assert seen["public:guest"]["daily"][0] == {"day": seen["public:guest"]["daily"][0]["day"], "n": 1,
                                                 "pred_mix": {"BenignPositive": 1.0}}
    assert seen["public:guest"]["n"] == 1
    assert seen["bob"]["n"] == 2 and seen["root"]["n"] == 2  # his own upload; admins see all


def test_model_shadow_compares_the_candidate_with_production(env, monkeypatch):
    monkeypatch.setenv("TRIAGECREW_JWT_KEY", JWT)
    graph, cases, _ = env([])
    client = TestClient(create_app(cases, graph))
    assert client.get("/model/shadow").status_code == 401
    assert client.get("/model/shadow", headers=tok("v", "viewer")).json() == {"available": False,
                                                                               "detail": "no candidate model"}
    cases.register_model("v1", "models/phase1", {}, stage="production")
    cases.register_model("v2", "models/v2", {})
    prod = {"pred": "BenignPositive", "p_TP": 0.01, "route": "fast_path", "model_version": "v1"}
    for i, cand in enumerate([{"pred": "BenignPositive", "p_TP": 0.02, "route": "fast_path"}] * 3
                             + [{"pred": "TruePositive", "p_TP": 0.7, "route": "crew"}]):
        cases.add_shadow(f"7:{i}", "v2", prod, cand)
    cases.add_label("7:3", "TruePositive", "carol", "analyst", "correction")  # the candidate was right
    bob_org = cases.tenant_org("bob")
    cases.add_shadow(f"{bob_org}:5", "v2", prod, {"pred": "TruePositive", "p_TP": 0.7, "route": "crew"})
    body = client.get("/model/shadow", headers=tok("v", "viewer")).json()
    assert (body["candidate"], body["production"], body["n"], body["agreement"]) == ("v2", "v1", 4, 0.75)
    assert body["route_changes"] == {"to_crew": 1, "to_fast_path": 0, "cases": ["7:3"]}  # bob's upload hidden
    assert body["labelled"] == {"n": 1, "production_accuracy": 0.0, "candidate_accuracy": 1.0}
    assert body["gate"] == {"incidents": 5, "min_incidents": 200, "met": False}
    assert client.get("/model/shadow", headers=tok("root", "admin")).json()["n"] == 5
