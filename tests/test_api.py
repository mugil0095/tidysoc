import json

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

from tests.fakes import FakeStore
from tests.test_crew_graph import CASE, CONTAIN, DOWN, FINISH, KEY, TP, by_schema, events, fails_once, lost_state, work
from triagecrew.api.app import GUEST, create_app
from triagecrew.api.auth import issue_token
from triagecrew.crew.graph import run_case
from triagecrew.crew.store import ACTIVITY, FOUND, CaseStore
from triagecrew.ingest import MAX_BYTES

JWT = "j" * 40


def tok(sub, role):
    return {"Authorization": "Bearer " + issue_token(sub, role, 5, JWT)}


def open_case(client, who, case=CASE):
    return client.get(f"/cases/{case}", headers=tok(who, "approver")).json()


def choose(client, who, approve, case=CASE, role="approver", seen=None):
    """One person's click, on the page they opened earlier (`seen`) or have just opened."""
    body = {"approve": approve, "proposal_id": (seen or open_case(client, who, case))["proposal_id"]}
    return client.post(f"/cases/{case}/decision", json=body, headers=tok(who, role))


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
    assert choose(client, "v", True, role="viewer").status_code == 403
    assert cases.actions(CASE) == []



def test_the_list_shows_the_latest_grade_and_the_proposal(api):
    client, cases = api()
    cases.audit(CASE, "routed_to_crew", pred="BenignPositive", p_TP=0.2)
    cases.audit(CASE, "routed_to_crew", pred="TruePositive", p_TP=0.9)  # graded again
    [row] = client.get("/cases", headers=tok("v", "viewer")).json()
    assert (row["grade"], row["p_tp"]) == ("TruePositive", 0.9)
    assert row["proposal"]["action"] == "contain_account" and row["summary"] and row["created_at"]



def test_visitors_of_the_public_demo_see_no_names_or_error_traces(api):
    client, cases = api()
    assert choose(client, "alice", True).json()["status"] == "actioned"
    client.post(f"/cases/{CASE}/grade", json={"grade": "TruePositive"}, headers=tok("bella", "analyst"))
    cases.audit(CASE, "escalated", reason="worker_error", trace="File /app/secret_path.py")
    guest, person = (client.get(f"/cases/{CASE}", headers=tok(*who)) for who in (("public:guest", "viewer"),
                                                                                ("carol", "viewer")))
    assert "alice" in person.text and "bella" in person.text
    for hidden in ("alice", "bella", "secret_path"):
        assert hidden not in guest.text
    body = guest.json()  # what happened is still there
    assert [a["decision"] for a in body["approvals"]] == ["approve"] and body["actions"][0]["action"] == "contain_account"
    assert {"decision", "graded", "escalated"} <= {e["event"] for e in body["audit"]}


def test_the_upload_format_comes_from_the_parser(api):
    client, _ = api()
    f = client.get("/alerts/format", headers=tok("v", "viewer")).json()
    assert f["max_rows"] == 5000 and "IncidentId" in f["required"] and "ThreatFamily" in f["kept_as_typed"]
    assert "IncidentGrade" not in f["kept_as_typed"] and f["template"].startswith("IncidentId,")


def test_approver_identity_comes_from_the_token(api):
    client, cases = api(devices=5)  # needs two people
    for _ in range(2):  # same subject, two different tokens
        r = choose(client, "Alice", True)
        assert r.json()["status"] == "awaiting_approval"
    r = choose(client, "bob", True)
    assert r.json()["status"] == "actioned"
    assert {a["approver"] for a in cases.approvals(CASE)} == {"alice", "bob"}


def test_decision_on_a_closed_case_is_refused_and_audited(api):
    client, cases = api()
    choose(client, "alice", False)
    r = choose(client, "bob", True)
    assert r.status_code == 409 and cases.actions(CASE) == []
    assert cases.audit_log(CASE)[-1]["event"] == "decision_ignored"


def test_a_decision_that_did_not_count_never_looks_like_success(api, monkeypatch):
    client, cases = api()
    cases.create("5:6", "5", "6")
    cases.update("5:6", status="awaiting_approval")  # a database error kept the crew's state from being saved
    r = choose(client, "alice", False, case="5:6")
    assert r.status_code == 409 and "not recorded" in r.json()["detail"]
    real = cases.claim
    monkeypatch.setattr(cases, "claim", lambda c, old, new: cases.update(c, status="deciding") or real(c, old, new))
    r = choose(client, "bob", False)
    assert r.status_code == 409  # someone else was faster, after this request had seen the case waiting


# what the first investigation proposed; by_schema() proposes CONTAIN the next time
FIRST = CONTAIN.model_copy(update={"action": "isolate_device", "target_col": "DeviceId", "target_value": "9"})


@pytest.mark.parametrize("approve", [True, False])
@pytest.mark.parametrize("refused_first", [False, True])
def test_a_decision_never_counts_for_a_proposal_the_person_did_not_see(env, monkeypatch, approve, refused_first):
    monkeypatch.setenv("TRIAGECREW_JWT_KEY", JWT)
    graph, cases, llm = env([])
    by_schema(llm)
    lost_state(graph, cases, "queued", FIRST)  # cut off after showing the first proposal
    client = TestClient(create_app(cases, graph))
    page = open_case(client, "bob")
    assert page["proposal"]["action"] == "isolate_device"
    if refused_first:
        assert choose(client, "alice", True).status_code == 409
    assert work(graph, cases) == "awaiting_approval"

    r = choose(client, "bob", approve, seen=page)
    assert r.status_code == 409 and "proposal has changed" in r.json()["detail"]
    assert "open the case again" in r.json()["detail"].lower()
    case = open_case(client, "bob")
    assert (case["status"], case["approvals"], case["actions"]) == ("awaiting_approval", [], [])
    assert events(cases)[-1] == ("decision_not_counted", {
        "approver": "bob", "approve": approve, "reason": "proposal changed", "seen": page["proposal_id"]})

    r = choose(client, "bob", approve, seen=case)
    assert r.json() == {"status": "actioned" if approve else "rejected"}
    assert [(a["action"], a["target_value"]) for a in cases.actions(CASE)] == ([("contain_account", "A")] if approve else [])


def test_a_page_opened_before_somebody_elses_approval_still_counts(api):
    client, cases = api(devices=5)
    page = open_case(client, "bob")
    assert choose(client, "alice", True).json()["status"] == "awaiting_approval"
    assert choose(client, "bob", True, seen=page).json()["status"] == "actioned"


def test_a_decision_that_does_not_say_which_proposal_is_refused(api):
    client, cases = api()
    for extra in ({}, {"proposal_id": None}):
        r = client.post(f"/cases/{CASE}/decision", json={"approve": True} | extra, headers=tok("alice", "approver"))
        assert r.status_code == 422 and "proposal_id" in r.text
    assert choose(client, "alice", True, seen={"proposal_id": ""}).status_code == 409
    assert cases.approvals(CASE) == [] and cases.actions(CASE) == []


@pytest.mark.parametrize("failing", ["get", "audit", "add_approval", "add_action"])
def test_a_database_error_in_a_decision_tells_the_person_to_decide_again(api, monkeypatch, failing):
    client, cases = api()
    page = open_case(client, "alice")
    fails_once(monkeypatch, cases, failing)
    r = choose(client, "alice", True, seen=page)
    assert r.status_code == 503 and "safe" in r.json()["detail"] and str(DOWN) not in r.text
    assert choose(client, "alice", True, seen=page).json() == {"status": "actioned"}
    assert len(cases.approvals(CASE)) == len(cases.actions(CASE)) == 1


def test_a_rejection_after_the_action_ran_is_told_so(api, monkeypatch):
    client, cases = api()
    cases.add_approval(CASE, "alice", "approve")  # what is left when nothing after the action could be saved
    cases.add_action(CASE, "contain_account", "AccountUpn", "A", "alice")
    r = choose(client, "bob", False)
    assert r.status_code == 409 and "already run" in r.json()["detail"]
    assert cases.get(CASE)["status"] == "actioned"


def test_unknown_case_bad_ids_and_big_bodies(api):
    client, _ = api()
    h = tok("root", "admin")
    assert client.get("/cases/9:9", headers=h).status_code == 404
    assert client.get("/cases/drop table", headers=h).status_code in (404, 422)
    assert client.post("/incidents", json={"org_id": "1; --", "incident_id": "2"}, headers=h).status_code == 422
    assert client.post("/incidents", content=json.dumps({"org_id": "1", "incident_id": "2", "x": "a" * 20_000}),
                       headers=h | {"Content-Type": "application/json"}).status_code == 413



def test_a_body_that_hides_its_size_is_refused(api):
    client, _ = api()
    assert client.post("/alerts", content=iter([b"x" * 10])).status_code == 411  # no login either
    assert client.post("/incidents", content=iter([b"x" * 10]), headers=tok("root", "admin")).status_code == 411


def test_admin_enqueues_once_and_analyst_cannot(api):
    client, cases = api()
    body = {"org_id": "7", "incident_id": "8"}
    assert client.post("/incidents", json=body, headers=tok("a", "analyst")).status_code == 403
    j1 = client.post("/incidents", json=body, headers=tok("root", "admin")).json()["job_id"]
    assert client.post("/incidents", json=body, headers=tok("root", "admin")).json()["job_id"] == j1
    assert len(cases.jobs()) == 1


def test_submitting_or_uploading_again_still_wakes_the_worker(api, tmp_path, monkeypatch):
    """The job may have been queued by another process, which an idle worker has not seen."""
    monkeypatch.setattr("triagecrew.ingest.UPLOADS", tmp_path)
    client, cases = api()
    for path, send in (("/incidents", {"json": {"org_id": "5", "incident_id": "6"}}), ("/alerts", {"content": CSV})):
        for _ in range(2):
            writes = ACTIVITY.writes
            assert client.post(path, headers=tok("root", "admin"), **send).status_code == 200
            assert ACTIVITY.writes > writes, path
    assert len(cases.jobs()) == 2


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
    codes = [choose(client, "alice", False).status_code
             for _ in range(3)]
    assert codes[-1] == 429 == client.post(f"/cases/{CASE}/undo", headers=tok("alice", "approver")).status_code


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
    big = client.post("/alerts", content=b"x" * (MAX_BYTES + 1), headers=headers)
    assert big.status_code == 413


def test_the_names_in_a_file_go_back_to_the_uploader_and_are_not_stored(api, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client, cases = api()
    body = (CSV.replace(b"EvidenceRole", b"EvidenceRole,AccountUpn").replace(b"Impacted", b"Impacted,bob@corp.com")
            .replace(b"Related", b"Related,"))
    got = client.post("/alerts", content=body, headers=tok("alice", "uploader") | {"Content-Type": "text/csv"}).json()
    [file] = (tmp_path / "data" / "uploads").glob("*.parquet")
    stored = pl.read_parquet(file)
    assert got["names"] == {str(stored["AccountUpn"][0]): "bob@corp.com", got["incidents"][0]: "INC-9"}
    kept = f"{stored.to_dicts()} {cases.jobs()} {cases._rows('SELECT * FROM audit')}"
    assert "uploaded" in kept and "bob@corp.com" not in kept and "INC-9" not in kept


def test_an_upload_names_the_incidents_whose_new_alerts_are_not_checked(api, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client, cases = api()
    alice = tok("alice", "uploader")

    def upload(minute):
        cases._x("UPDATE jobs SET status = 'done'")
        body = CSV.replace(b"T06:06", b"T06:%d" % minute)
        return client.post("/alerts", content=body, headers=alice | {"Content-Type": "text/csv"}).json()
    [case] = upload(10)["typed"]
    assert upload(20)["decided"] == []  # new alerts, but nobody has decided anything: it is checked again
    assert client.post(f"/cases/{case}/grade", json={"grade": "FalsePositive"}, headers=alice).status_code == 200
    assert [upload(minute)["decided"] for minute in (20, 30)] == [[], [case]]  # nothing new, then a new alert
    cases.create(case, *case.split(":"))
    cases.audit(case, "graded_again", because="new alerts")
    seen = client.get(f"/cases/{case}", headers=alice).json()["audit"]  # what web/src/words.ts tells the story from
    assert [json.loads(e["detail_json"]) for e in seen if e["event"] != "graded"] == [
        {"rows": 1, "decided": False}, {"rows": 1, "decided": True}, {"because": "new alerts"}]


def test_grades_in_a_file_count_as_the_uploaders_own(api, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client, cases = api()
    alice = tok("alice", "uploader")

    def upload(minute=6, who=alice, **grades):
        rows = [f"{i},A-{i},2024-06-04T06:{minute:02}:15.000Z,7,InitialAccess,User,Impacted,{g}" for i, g in grades.items()]
        body = "\n".join([CSV.split(b"\n")[0].decode() + ",IncidentGrade", *rows]).encode()
        return client.post("/alerts", content=body, headers=who | {"Content-Type": "text/csv"}).json()

    def known():
        return {name[case]: grade for case, grade in cases.own_grades(got["org_id"]).items()}
    got = upload(a="TruePositive", b="BenignPositive", c="")
    name, case = got["typed"], {typed: case for case, typed in got["typed"].items()}
    assert got["graded"] == {"TruePositive": 1, "BenignPositive": 1} and known() == {"a": "TruePositive", "b": "BenignPositive"}
    assert {(lb["analyst"], lb["role"], lb["source"]) for lb in cases.labels()} == {("alice", "uploader", "upload")}
    assert {j["case_key"] for j in cases.jobs("queued")} == set(name)  # the worker closes the graded ones
    assert client.get("/alerts/grades", headers=alice).json()["next"] == [case["c"]]

    grade = {"json": {"grade": "FalsePositive"}, "headers": alice}
    assert client.post(f"/cases/{case['a']}/grade", **grade).status_code == 200
    upload(a="TruePositive", b="BenignPositive", c="")
    assert known()["a"] == "FalsePositive"  # the file says nothing new: the correction made here stands
    cases._x("UPDATE jobs SET status = 'done'")
    assert upload(minute=7, a="TruePositive", b="TruePositive", c="")["decided"] == []  # b's new alert was known to them
    assert known() == {"a": "FalsePositive", "b": "TruePositive"}
    upload(who=tok("dan", "admin"), a="TruePositive")
    assert {(lb["analyst"], lb["role"]) for lb in cases.labels()} == {("alice", "uploader"), ("dan", "admin")}


def test_a_stranger_who_signed_in_may_upload_a_little_and_nothing_else(api, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client, cases = api()
    cases.add_spot_check(CASE)
    choose(client, "alice", True)
    stranger = tok("mallory", "uploader")
    detail = client.get(f"/cases/{CASE}", headers=stranger)
    assert detail.status_code == 200 and "alice" not in detail.text
    for method, url in (("POST", f"/cases/{CASE}/grade"), ("POST", f"/spot-checks/{CASE}"), ("GET", "/spot-checks")):
        body = {"json": {"grade": "FalsePositive"}} if method == "POST" else {}
        assert client.request(method, url, headers=stranger, **body).status_code == 403
    assert cases.latest_labels() == []

    def send(who, incidents=1):
        head, row = CSV.split(b"\n")[:2]
        rows = [row.replace(b"INC-9", b"INC-%d" % i) for i in range(incidents)]
        return client.post("/alerts", content=b"\n".join([head, *rows]), headers=who | {"Content-Type": "text/csv"}).status_code
    assert send(stranger, 51) == 422 and [j["case_key"] for j in cases.jobs()] == [CASE]  # alice's approval
    assert [send(stranger) for _ in range(6)] == [200] * 5 + [429]
    assert send(tok("bob", "uploader")) == 200  # per person
    assert [send(tok("carol", "analyst"), 51) for _ in range(6)] == [200] * 6  # people with a role are trusted
    f = client.get("/alerts/format", headers=stranger).json()
    assert (f["max_incidents"], f["files_a_day"]) == (50, 5)
    assert "max_incidents" not in client.get("/alerts/format", headers=tok("carol", "analyst")).json()


def test_other_peoples_uploaded_cases_are_hidden(api):
    client, cases = api()
    bob_org = cases.tenant_org("bob")
    cases.create(f"{bob_org}:5", str(bob_org), "5")
    cases.add_spot_check(f"{bob_org}:5")
    seen = lambda who, role: [c["case_id"] for c in client.get("/cases", headers=tok(who, role)).json()]  # noqa: E731
    assert f"{bob_org}:5" in seen("bob", "analyst") and f"{bob_org}:5" in seen("root", "admin")
    assert seen("alice", "approver") == [CASE]  # GUIDE cases stay visible to everyone
    cases.enqueue((str(bob_org), "5"), source="upload:bob")
    totals = lambda who, role: {k: sum(v.values()) for k, v in client.get(  # noqa: E731
        "/status", headers=tok(who, role)).json().items() if v}
    assert totals("alice", "approver") == {"cases": 1} and totals("bob", "analyst") == {"jobs": 1, "cases": 2}
    assert client.get(f"/cases/{bob_org}:5", headers=tok("alice", "approver")).status_code == 404
    r = client.post(f"/cases/{bob_org}:5/decision", json={"approve": True, "proposal_id": "0"},
                    headers=tok("alice", "approver"))
    assert r.status_code == 404
    assert client.get("/spot-checks", headers=tok("alice", "analyst")).json() == []
    assert client.post(f"/spot-checks/{bob_org}:5", json={"grade": "FalsePositive"},
                       headers=tok("alice", "analyst")).status_code == 404


def uploaded_case(graph, cases, llm, owner):
    """An incident somebody uploaded, investigated up to the proposal."""
    org = str(cases.tenant_org(owner))
    cited = {"cited_evidence": [f"ev:{org}:5:7"]}
    llm.script = [FINISH, TP.model_copy(update=cited), CONTAIN.model_copy(update=cited)]
    cases.enqueue((org, "5"), source=f"upload:{owner}")
    assert run_case(graph, cases, (org, "5")) == "awaiting_approval"
    return f"{org}:5"


@pytest.mark.parametrize("role", ["uploader", "analyst"])
@pytest.mark.parametrize("approve, status", [(True, "actioned"), (False, "rejected")])
def test_people_without_the_approver_role_decide_on_their_own_uploads_only(env, monkeypatch, role, approve, status):
    monkeypatch.setenv("TRIAGECREW_JWT_KEY", JWT)
    graph, cases, llm = env([FINISH, TP, CONTAIN])
    run_case(graph, cases, KEY)
    mine, his = (uploaded_case(graph, cases, llm, who) for who in ("alice", "bob"))
    client = TestClient(create_app(cases, graph))
    seen = client.get(f"/cases/{CASE}", headers=tok("alice", role)).json()
    assert [choose(client, "alice", approve, case, role, seen).status_code for case in (CASE, his)] == [403, 404]
    assert cases.approvals(CASE) == cases.approvals(his) == []
    assert choose(client, "alice", approve, mine, "viewer").status_code == 403
    assert choose(client, "alice", approve, mine, role).json() == {"status": status}


def test_a_far_reaching_case_from_an_upload_needs_its_uploader_and_an_admin(env, monkeypatch):
    monkeypatch.setenv("TRIAGECREW_JWT_KEY", JWT)
    graph, cases, llm = env([], store=FakeStore(devices=5))
    case = uploaded_case(graph, cases, llm, "alice")
    client = TestClient(create_app(cases, graph))
    page = lambda: client.get(f"/cases/{case}", headers=tok("alice", "uploader"))  # noqa: E731
    for _ in range(2):  # nobody counts twice
        assert choose(client, "Alice", True, case, "uploader").json() == {"status": "awaiting_approval"}
    assert [a["approver"] for a in page().json()["approvals"]] == ["alice"]  # tells the page that they have decided
    assert choose(client, "root", True, case, "admin", page().json()).json() == {"status": "actioned"}
    assert "root" not in page().text and [a.get("approver") for a in page().json()["approvals"]] == ["alice", None]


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


@pytest.mark.parametrize("reason, given, status", [
    ("no_action", "TruePositive", "closed_by_person"), ("llm_unavailable", "TruePositive", "escalated"),
    ("disagrees_with_model", "TruePositive", "investigating"), ("linked_attack", "TruePositive", "investigating"),
    ("linked_attack", "BenignPositive", "closed_by_person"), ("similar_attack", "TruePositive", "investigating"),
    ("similar_attack", "BenignPositive", "closed_by_person"), ("model_unsure", "TruePositive", "investigating"),
    ("model_unsure", "FalsePositive", "closed_by_person")])
def test_a_grade_closes_a_case_handed_to_a_person_unless_the_agents_go_on_with_it(api, reason, given, status):
    client, cases = api()

    def grade(who, role):
        r = client.post(f"/cases/{CASE}/grade", json={"grade": given}, headers=tok(who, role))
        return r.status_code, cases.get(CASE)["status"]
    assert grade("carol", "analyst") == (200, "awaiting_approval")  # an action still needs its approval
    cases.update(CASE, status="escalated", reason=reason)
    assert grade("dave", "uploader") == (403, "escalated")
    assert grade("carol", "analyst") == (200, status)


def test_an_uploader_closes_their_own_handed_over_case(env, monkeypatch):
    monkeypatch.setenv("TRIAGECREW_JWT_KEY", JWT)
    graph, cases, llm = env([])
    case = uploaded_case(graph, cases, llm, "alice")
    cases.update(case, status="escalated", reason="no_action")
    client = TestClient(create_app(cases, graph))
    for who, code in (("bob", 404), ("alice", 200)):
        assert client.post(f"/cases/{case}/grade", json={"grade": "TruePositive"}, headers=tok(who, "uploader")).status_code == code
    assert cases.get(case)["status"] == "closed_by_person"


def test_spot_check_grade_is_also_a_label(api):
    client, cases = api()
    cases.add_spot_check("5:6")
    client.post("/spot-checks/5:6", json={"grade": "FalsePositive"}, headers=tok("carol", "analyst"))
    assert [(r["case_id"], r["source"]) for r in cases.latest_labels()] == [("5:6", "spot_check")]


@pytest.mark.parametrize("url", ["/spot-checks/{}", "/cases/{}/grade"])
def test_a_grade_opens_a_closed_attack_again_and_closes_a_case_that_waits_for_one(api, url):
    client, cases = api()
    for case, was, given, status in (("5:6", "auto_closed", "TruePositive", "investigating"),
                                     ("5:7", "auto_closed", "FalsePositive", "auto_closed"),
                                     ("5:8", "escalated", "FalsePositive", "closed_by_person")):
        cases.create(case, *case.split(":"))
        cases.update(case, status=was)
        cases.add_spot_check(case)
        assert client.post(url.format(case), json={"grade": given}, headers=tok("carol", "analyst")).json() == {"ok": True}
        assert cases.get(case)["status"] == status
    assert {j["case_key"]: j["reason"] for j in cases.jobs("queued")} == {"5:6": FOUND}


def test_an_approved_action_has_the_worker_look_for_linked_cases(api):
    client, cases = api()
    assert choose(client, "alice", True).json() == {"status": "actioned"}
    assert {j["case_key"]: j["reason"] for j in cases.jobs("queued")} == {CASE: FOUND}


def test_visitors_see_which_case_a_linked_one_was_handed_over_for(api):
    client, cases = api()
    cases.create("5:6", "5", "6")
    cases.update("5:6", status="auto_closed")
    assert cases.hand_over("5:6", "linked_attack", attack="5:7")
    audit = client.get("/cases/5:6", headers=tok(GUEST, "viewer")).json()["audit"]
    assert json.loads(audit[-1]["detail_json"]) == {"reason": "linked_attack", "attack": "5:7"}


def test_visitors_see_which_attack_a_case_is_most_like(api):
    client, cases = api()
    cases.create("5:6", "5", "6")
    cases.update("5:6", status="closed_no_action")
    cases.audit("5:6", "routed_to_crew", pred="BenignPositive", route="fast_path", similar_attack={"attack": "5:4", "shared": 3})
    assert cases.hand_over("5:6", "similar_attack", attack="5:4", shared=3, case=True)
    routed, handed = (json.loads(e["detail_json"]) for e in client.get("/cases/5:6", headers=tok(GUEST, "viewer")).json()["audit"])
    assert routed["similar_attack"] == {"attack": "5:4", "shared": 3}  # why the agents looked at it at all
    assert handed == {"reason": "similar_attack", "attack": "5:4", "shared": 3, "case": True}


def test_nobody_grades_someone_elses_upload(api):
    client, cases = api()
    bob_org = cases.tenant_org("bob")
    cases.create(f"{bob_org}:5", str(bob_org), "5")
    assert client.post(f"/cases/{bob_org}:5/grade", json={"grade": "TruePositive"},
                       headers=tok("alice", "analyst")).status_code == 404
    assert cases.latest_labels() == []


def test_uploaders_teach_the_model_with_their_own_incidents_only(api, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client, cases = api(per_minute=99)
    alice, bob = tok("alice", "uploader"), tok("bob", "uploader")

    def progress(who):
        return client.get("/alerts/grades", headers=who).json()

    def grade(who, case, grade="FalsePositive"):
        return client.post(f"/cases/{case}/grade", json={"grade": grade}, headers=who).status_code

    def upload(who, incidents):
        head, row = CSV.split(b"\n")[:2]
        body = b"\n".join([head, *(row.replace(b"INC-9", b"INC-%d" % i) for i in range(incidents))])
        return client.post("/alerts", content=body, headers=who | {"Content-Type": "text/csv"}).json()
    nothing = {"agreement": {"compared": 0, "same": 0, "attacks": 0, "found": 0}}
    assert progress(alice) == {"graded": 0, "steps": [5, 20], "next": []} | nothing and cases.org_owners() == {}  # looking is free
    assert client.get("/alerts/grades", headers=tok("v", "viewer")).status_code == 403
    up, other = upload(alice, 30), upload(bob, 1)
    mine, his = [f"{r['org_id']}:{i}" for r in (up, other) for i in r["incidents"]][:30], next(iter(other["typed"]))
    assert set(up["typed"]) == set(mine) and set(up["typed"].values()) == {f"INC-{i}" for i in range(30)}

    first = progress(alice)["next"]
    assert len(first) == 5 and set(first) < set(mine) and first != sorted(mine)[:5]  # the app picks, whatever the order
    assert grade(alice, first[0]) == 200  # the worker has not got to it yet
    assert progress(alice) == {"graded": 1, "steps": [5, 20], "next": first[1:]} | nothing
    assert grade(alice, first[0], "TruePositive") == 200 and progress(alice)["graded"] == 1  # corrected
    assert [grade(alice, case) for case in (his, CASE, f"{up['org_id']}:1")] == [404, 403, 404]
    assert grade(bob, first[0]) == grade(tok("carol", "analyst"), first[0]) == 404
    assert set(cases.own_grades(up["org_id"])) == {first[0]} and {lb["role"] for lb in cases.labels()} == {"uploader"}

    done = next(case for case in mine if case not in first)
    cases._x("UPDATE jobs SET status = 'done' WHERE case_key = ?", (done,))
    cases.create(done, *done.split(":"))
    cases.update(done, status="closed_no_action")
    assert [grade(alice, case) for case in first[1:]] == [200] * 4
    assert [j["reason"] for j in cases.jobs() if j["case_key"] == done] == ["own grades"]  # graded again after the fifth
    second = progress(alice)
    assert second["graded"] == 5 and len(second["next"]) == 5 and not set(first) & set(second["next"])
    for _ in range(3):
        assert {grade(alice, case) for case in progress(alice)["next"]} == {200}
    assert progress(alice) == {"graded": 20, "steps": [5, 20], "next": []} | nothing
    cases.audit(first[0], "compared", pred="TruePositive", own_grades=19)
    cases.audit(first[1], "compared", pred="TruePositive", own_grades=19)
    assert progress(alice)["agreement"] == {"compared": 2, "same": 1, "attacks": 1, "found": 1}
    assert progress(bob)["agreement"] == nothing["agreement"]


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
    cases.add_label(f"{bob_org}:5", "TruePositive", "bob", "uploader", "correction")  # never speaks for the candidate
    body = client.get("/model/shadow", headers=tok("v", "viewer")).json()
    assert (body["candidate"], body["production"], body["n"], body["agreement"]) == ("v2", "v1", 4, 0.75)
    assert body["route_changes"] == {"to_crew": 1, "to_fast_path": 0, "cases": ["7:3"]}  # bob's upload hidden
    assert body["labelled"] == {"n": 1, "production_accuracy": 0.0, "candidate_accuracy": 1.0}
    assert body["gate"] == {"incidents": 5, "min_incidents": 200, "met": False}
    everything = client.get("/model/shadow", headers=tok("root", "admin")).json()
    assert everything["n"] == 5 and everything["labelled"] == body["labelled"]


def _bundle(root, version, f1=0.91, compared=("v1", 0.90), upper=0.008, files=("golden.json", "requirements-lock.txt")):
    """A model folder as scripts/retrain.py writes it (only what promotion reads)."""
    d = root / version
    d.mkdir(parents=True)
    card = {"version": version,
            "metrics": {"test_macro_f1": f1, "router": {"max_tp_autoclosed": 0.01, "tp_autoclosed_upper": upper}},
            "compared_with": compared and {"version": compared[0], "test_macro_f1": compared[1],
                                           "test_incidents": 303220}}
    (d / "model.json").write_text(json.dumps(card))
    for f in files:
        (d / f).write_text("{}")
    return d.as_posix()


def _shadowed(cases, version, n):
    prod = {"pred": "BenignPositive", "p_TP": 0.01, "route": "fast_path", "model_version": "v1"}
    for i in range(n):
        cases.add_shadow(f"7:{i}", version, prod, prod)


def _registry(cases, tmp_path, **card):
    cases.register_model("v1", _bundle(tmp_path, "v1", compared=None), {}, stage="production")
    cases.register_model("v2", _bundle(tmp_path, "v2", **card), {})


def test_promotion_needs_an_admin_and_every_gate(env, monkeypatch, tmp_path):
    monkeypatch.setenv("TRIAGECREW_JWT_KEY", JWT)
    graph, cases, _ = env([])
    client = TestClient(create_app(cases, graph))
    _registry(cases, tmp_path)
    p = client.get("/model/promotion", headers=tok("v", "viewer")).json()
    assert (p["candidate"], p["production"], p["ready"]) == ("v2", "v1", False)
    assert [c["ok"] for c in p["checks"]] == [True, True, True, False]  # only the shadow run is missing
    assert "0 of 200" in p["checks"][3]["detail"]

    assert client.post("/model/promote", json={"version": "v2"}, headers=tok("a", "approver")).status_code == 403
    refused = client.post("/model/promote", json={"version": "v2"}, headers=tok("root", "admin"))
    assert refused.status_code == 409 and "shadow" in refused.json()["detail"]
    assert cases.production()["version"] == "v1"

    _shadowed(cases, "v2", 200)
    assert client.get("/model/promotion", headers=tok("v", "viewer")).json()["ready"] is True
    wrong = client.post("/model/promote", json={"version": "v9"}, headers=tok("root", "admin"))
    assert wrong.status_code == 409  # not the candidate the checks were shown for
    done = client.post("/model/promote", json={"version": "v2"}, headers=tok("root", "admin"))
    assert done.json() == {"production": "v2", "previous": "v1"}
    assert {m["version"]: m["stage"] for m in cases.models()} == {"v1": "retired", "v2": "production"}
    [entry] = [e for e in cases.audit_log("model:v2") if e["event"] == "model_promoted"]
    detail = json.loads(entry["detail_json"])
    assert detail["by"] == "root" and detail["previous"] == "v1" and len(detail["checks"]) == 4


@pytest.mark.parametrize("card, failing", [
    ({"f1": 0.89}, 0),                       # worse than production on the same test incidents
    ({"compared": ("v0", 0.80)}, 0),         # compared with a model that is not production now
    ({"compared": None}, 0),                 # never compared
    ({"upper": 0.012}, 1),                   # the router cap is not proven at 95% confidence
    ({"upper": None}, 1),
    ({"files": ("golden.json",)}, 2),        # no version lock
])
def test_each_gate_refuses_on_its_own(env, monkeypatch, tmp_path, card, failing):
    monkeypatch.setenv("TRIAGECREW_JWT_KEY", JWT)
    graph, cases, _ = env([])
    client = TestClient(create_app(cases, graph))
    _registry(cases, tmp_path, **card)
    _shadowed(cases, "v2", 200)
    p = client.get("/model/promotion", headers=tok("v", "viewer")).json()
    assert [i for i, c in enumerate(p["checks"]) if not c["ok"]] == [failing] and p["ready"] is False
    assert client.post("/model/promote", json={"version": "v2"}, headers=tok("root", "admin")).status_code == 409


def test_rollback_restores_the_previous_version_and_never_brings_the_bad_one_back(env, monkeypatch, tmp_path):
    monkeypatch.setenv("TRIAGECREW_JWT_KEY", JWT)
    graph, cases, _ = env([])
    client = TestClient(create_app(cases, graph))
    _registry(cases, tmp_path)
    assert client.get("/model/promotion", headers=tok("v", "viewer")).json()["rollback_to"] is None
    assert client.post("/model/rollback", json={"to": "v1"}, headers=tok("root", "admin")).status_code == 409
    _shadowed(cases, "v2", 200)
    client.post("/model/promote", json={"version": "v2"}, headers=tok("root", "admin"))
    assert client.get("/model/promotion", headers=tok("v", "viewer")).json()["rollback_to"] == "v1"

    assert client.post("/model/rollback", json={"to": "v1"}, headers=tok("a", "approver")).status_code == 403
    assert client.post("/model/rollback", json={"to": "v0"}, headers=tok("root", "admin")).status_code == 409
    back = client.post("/model/rollback", json={"to": "v1"}, headers=tok("root", "admin"))
    assert back.json() == {"production": "v1", "previous": "v2"}
    assert {m["version"]: m["stage"] for m in cases.models()} == {"v1": "production", "v2": "rolled_back"}
    assert cases.candidate() is None  # the worker stops shadowing it, and it cannot be promoted again
    assert [e["event"] for e in cases.audit_log("model:v1")] == ["model_rolled_back"]
    p = client.get("/model/promotion", headers=tok("v", "viewer")).json()
    assert (p["rollback_to"], p["candidate"]) == (None, None)


def test_rollback_refuses_a_version_whose_folder_is_gone(env, monkeypatch, tmp_path):
    import shutil

    monkeypatch.setenv("TRIAGECREW_JWT_KEY", JWT)
    graph, cases, _ = env([])
    client = TestClient(create_app(cases, graph))
    _registry(cases, tmp_path)
    _shadowed(cases, "v2", 200)
    client.post("/model/promote", json={"version": "v2"}, headers=tok("root", "admin"))
    shutil.rmtree(tmp_path / "v1")  # a release that no longer ships it
    gone = client.post("/model/rollback", json={"to": "v1"}, headers=tok("root", "admin"))
    assert gone.status_code == 409 and "not on this server" in gone.json()["detail"]
    assert cases.production()["version"] == "v2"


def test_promotion_supersedes_older_candidates(env, monkeypatch, tmp_path):
    monkeypatch.setenv("TRIAGECREW_JWT_KEY", JWT)
    graph, cases, _ = env([])
    client = TestClient(create_app(cases, graph))
    _registry(cases, tmp_path)  # v1 production, v2 candidate
    cases.register_model("v3", _bundle(tmp_path, "v3"), {})  # newer: the one shadowed and promoted
    _shadowed(cases, "v3", 200)
    assert client.post("/model/promote", json={"version": "v3"}, headers=tok("root", "admin")).status_code == 200
    assert {m["version"]: m["stage"] for m in cases.models()} == {"v1": "retired", "v2": "superseded",
                                                                   "v3": "production"}
    assert cases.candidate() is None  # the worker does not start shadowing the old v2 against v3
    [entry] = [e for e in cases.audit_log("model:v3") if e["event"] == "model_promoted"]
    assert json.loads(entry["detail_json"])["superseded"] == ["v2"]


def test_model_health_recommends_a_retrain_on_drift_or_200_new_labels(env, monkeypatch):
    import time

    from triagecrew.drift import profile

    monkeypatch.setenv("TRIAGECREW_JWT_KEY", JWT)
    graph, cases, _ = env([])
    rng = np.random.default_rng(0)
    ref = profile(rng.poisson(3, (5000, 1)).astype(float), rng.choice(["TruePositive", "FalsePositive"], 5000),
                  ["n_alerts"])
    cases.add_label("7:900", "TruePositive", "carol", "analyst", "correction")  # before v1: the model may know it
    time.sleep(0.02)
    cases.register_model("v1", "models/phase1", {}, stage="production")
    time.sleep(0.02)
    client = TestClient(create_app(cases, graph, drift_reference=lambda model: ref))

    def advice():
        return client.get("/model/health", headers=tok("v", "viewer")).json()["retrain"]
    assert advice() == {"recommended": False, "reasons": [], "new_labels": 0, "min_labels": 200}
    for i in range(199):
        cases.add_label(f"7:{i}", "TruePositive", "carol", "analyst", "correction")
    cases.add_label("7:0", "FalsePositive", "dave", "analyst", "correction")  # the same case again: one label
    cases.add_label(f"{cases.tenant_org('bob')}:1", "TruePositive", "bob", "analyst", "correction")  # an upload
    cases.add_label("7:950", "TruePositive", "eve", "viewer", "correction")  # below analyst does not count
    assert advice()["new_labels"] == 199 and advice()["recommended"] is False
    cases.add_label("7:199", "TruePositive", "carol", "analyst", "correction")
    assert advice() == {"recommended": True, "new_labels": 200, "min_labels": 200,
                        "reasons": ["200 new labels from people since v1 became production"]}
    for i in range(600):  # every incident TruePositive: the predicted mix has moved
        cases.add_scored(f"1:{i}", "TruePositive", 0.9, [float(rng.poisson(3))], "v1")
    assert advice()["reasons"][1] == "recent alerts look different from its training data"  # shown to visitors as it is
