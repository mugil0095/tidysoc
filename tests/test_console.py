import httpx
import pytest

from triagecrew.console import app as console

CASE = {"case_id": "1:2", "status": "awaiting_approval", "reason": None, "approvers_needed": 1, "updated_at": 0}
DETAIL = CASE | {"verdict": {"grade": "TruePositive", "confidence": 0.9, "summary": "bad sign-in",
                             "cited_evidence": ["ev:1:2:7"]},
                 "proposal": {"action": "contain_account", "target_col": "AccountUpn", "target_value": "A", "reason": "r"},
                 "audit": [{"event": "routed_to_crew", "ts": 0, "case_id": "1:2",
                            "detail_json": '{"pred": "TruePositive", "p_TP": 0.9, "route": "crew"}'}],
                 "approvals": [], "actions": [], "proposal_id": "abc"}


@pytest.fixture
def api(monkeypatch):
    seen = []

    def fake(method, url, headers, **kw):
        seen.append((method, url, headers["Authorization"], kw.get("json")))
        if url.endswith("/cases"):
            body, code = [CASE], 200
        elif url.endswith("/decision"):
            body, code = ({"detail": "needs role approver"}, 403) if "viewer" in headers["Authorization"] \
                else ({"status": "actioned"}, 200)
        else:
            body, code = DETAIL, 200
        return httpx.Response(code, json=body, request=httpx.Request(method, url))
    monkeypatch.setattr(httpx, "request", fake)
    return seen


def test_lists_cases_with_the_token(api):
    rows, msg = console.list_cases("tok", "awaiting_approval")
    assert rows == [["1:2", "awaiting_approval", None, 1]] and msg == "1 case(s)"
    assert api[0][2] == "Bearer tok"


def test_case_detail_shows_model_verdict_and_proposal(api):
    md, seen = console.case_detail("tok", "1:2")
    assert seen == {"case_id": "1:2", "proposal_id": "abc"}
    assert "contain_account" in md and "bad sign-in" in md and "p(TP) 0.900" in md


def test_decisions_post_and_report_refusals(api):
    _, seen = console.case_detail("tok", "1:2")
    assert console.decide("tok", " 1:2 ", True, seen) == "Case 1:2 is now **actioned**."
    assert api[-1][0] == "POST" and api[-1][3] == {"approve": True, "proposal_id": "abc"}
    assert "Not allowed" in console.decide("viewer-tok", "1:2", False, seen)


def test_no_decision_on_a_case_that_is_not_the_one_on_screen(api):
    _, seen = console.case_detail("tok", "1:2")
    calls = len(api)
    for case, on_screen in (("1:3", seen), ("1:2", {}), ("1:2", None), ("", seen)):
        assert "Open the case first" in console.decide("tok", case, True, on_screen)
    assert len(api) == calls


def test_no_answer_to_a_decision_says_that_deciding_again_is_safe(api, monkeypatch):
    def slow(*a, **kw):
        raise httpx.ReadTimeout("timed out at db.internal")
    monkeypatch.setattr(httpx, "request", slow)
    msg = console.decide("tok", "1:2", True, {"case_id": "1:2", "proposal_id": "abc"})
    assert "safe" in msg and "db.internal" not in msg


def test_only_approvals_count_as_so_far(api, monkeypatch):
    monkeypatch.setitem(DETAIL, "approvals", [{"approver": "a", "decision": "approve"}, {"approver": "b", "decision": "reject"}])
    assert "1 so far" in console.case_detail("tok", "1:2")[0]


def test_a_case_being_decided_can_be_listed():
    assert "deciding" in console.STATUSES


def test_the_console_refuses_a_page_whose_proposal_was_replaced(env, monkeypatch):
    """The console's own functions against the real API and crew."""
    from fastapi.testclient import TestClient

    from tests.test_api import FIRST, JWT, tok
    from tests.test_crew_graph import by_schema, lost_state, work
    from triagecrew.api.app import create_app

    monkeypatch.setenv("TRIAGECREW_JWT_KEY", JWT)
    monkeypatch.setenv("TRIAGECREW_API", "http://testserver")
    graph, cases, llm = env([])
    by_schema(llm)
    lost_state(graph, cases, "queued", FIRST)
    client = TestClient(create_app(cases, graph))
    monkeypatch.setattr(httpx, "request", lambda method, url, timeout, **kw: client.request(method, url, **kw))
    bob = tok("bob", "approver")["Authorization"].removeprefix("Bearer ")
    md, seen = console.case_detail(bob, "1:2")
    assert "isolate_device" in md
    work(graph, cases)
    assert "proposal has changed" in console.decide(bob, "1:2", True, seen) and cases.actions("1:2") == []
    md, seen = console.case_detail(bob, "1:2")
    assert "contain_account" in md
    assert "**actioned**" in console.decide(bob, "1:2", True, seen)
    assert cases.actions("1:2")[0]["action"] == "contain_account"


def test_no_call_without_token_or_with_a_malformed_case_id(api):
    md, seen = console.case_detail("  ", "1:2")
    assert "token" in md and seen == {}  # nothing on screen to decide on
    assert "org:incident" in console.case_detail("tok", "1:2/../x")[0]
    assert api == []


def test_ui_builds_without_hf_sign_in_off_a_space(monkeypatch):
    monkeypatch.delenv("SYSTEM", raising=False)
    assert not console.build().expects_oauth  # off a Space Gradio would need this machine's own HF login


def test_the_example_case_is_a_finished_one_else_a_waiting_one(monkeypatch):
    have = {"actioned": ["1:1", "1:2"], "awaiting_approval": ["1:3"]}

    def fake(method, url, headers, params=None, **kw):
        body = [CASE | {"case_id": c} for c in have.get(params["status"], [])]
        return httpx.Response(200, json=body, request=httpx.Request(method, url))
    monkeypatch.setattr(httpx, "request", fake)
    assert console.example_case("tok") == "1:1"
    have["actioned"] = []
    assert console.example_case("tok") == "1:3"
    have["awaiting_approval"] = []
    assert console.example_case("tok") == ""


def test_only_a_visitor_without_sign_in_or_token_is_a_guest():
    assert console.is_guest(None, None) and console.is_guest(" ", None)
    assert not console.is_guest("pasted", None) and not console.is_guest(None, Profile("carol"))


def test_system_status_line(monkeypatch):
    def fake(method, url, headers, **kw):
        body = {"worker": {"stage": "running", "error": None, "model": "v1", "model_error": "could not load v2: x"},
                "jobs": {"queued": 3, "done": 5}, "cases": {"auto_closed": 4, "awaiting_approval": 1}}
        return httpx.Response(200, json=body, request=httpx.Request(method, url))
    monkeypatch.setattr(httpx, "request", fake)
    line = console.system_status("tok")
    assert "running" in line and "queued 3" in line and "auto_closed 4" in line
    assert "**Model:** v1 (could not load v2: x)" in line


class Profile:
    def __init__(self, username):
        self.username = username


def _claims(token):
    import jwt
    return jwt.decode(token, "k" * 40, algorithms=["HS256"])


def test_who_you_are_decides_the_token(monkeypatch):
    monkeypatch.setenv("TRIAGECREW_JWT_KEY", "k" * 40)
    monkeypatch.setenv("SPACE_AUTHOR_NAME", "Mugil3007")
    monkeypatch.setenv("TRIAGECREW_ROLES", "alice:approver, bob:viewer")
    monkeypatch.delenv("PUBLIC_DEMO", raising=False)
    assert console.session_token(" pasted ", None) == "pasted"  # a pasted token always wins
    assert _claims(console.session_token("", Profile("Mugil3007")))["role"] == "admin"  # the Space owner
    assert _claims(console.session_token("", Profile("Alice")))["role"] == "approver"
    assert _claims(console.session_token("", Profile("bob")))["role"] == "viewer"
    assert _claims(console.session_token("", Profile("carol")))["role"] == "analyst"  # anyone else signed in
    assert console.session_token("", None) == ""  # not signed in, no demo
    monkeypatch.setenv("PUBLIC_DEMO", "1")
    guest = _claims(console.session_token("", None))
    assert guest["role"] == "viewer" and guest["sub"] == "public:guest"  # ":" cannot be a Hugging Face name
    # the token box sits in a closed accordion: Gradio sends None until someone opens it
    assert _claims(console.session_token(None, None))["sub"] == "public:guest"
    assert _claims(console.session_token(None, Profile("carol")))["role"] == "analyst"


def test_upload_sends_the_csv(monkeypatch):
    seen = {}

    def fake(method, url, headers, **kw):
        seen.update(method=method, url=url, ctype=headers.get("Content-Type"), body=kw.get("content"))
        return httpx.Response(200, json={"org_id": 1000001, "rows": 2, "incidents": ["7"]},
                              request=httpx.Request(method, url))
    monkeypatch.setattr(httpx, "request", fake)
    msg = console.upload_alerts("tok", b"IncidentId,...\n")
    assert seen["url"].endswith("/alerts") and seen["ctype"] == "text/csv" and seen["body"] == b"IncidentId,...\n"
    assert "2 alert row(s)" in msg and "1000001" in msg
    assert "choose a CSV" in console.upload_alerts("tok", None)


def test_grade_correction_posts_the_grade(api):
    assert console.correct_grade("tok", "1:2", "BenignPositive") == "Saved BenignPositive for 1:2 as a label."
    assert api[-1][0] == "POST" and api[-1][1].endswith("/cases/1:2/grade") and api[-1][3] == {"grade": "BenignPositive"}


def test_case_detail_shows_the_latest_label(api, monkeypatch):
    monkeypatch.setitem(DETAIL, "labels", [{"grade": "FalsePositive", "analyst": "carol", "source": "spot_check"}])
    assert "**Label:** FalsePositive by carol (spot_check)" in console.case_detail("tok", "1:2")[0]


def test_model_health_renders_levels_and_the_daily_mix(monkeypatch):
    body = {"n": 150, "hours": 24, "level": "drift", "pred_psi": 0.31, "pred_mix": {"TruePositive": 1.0},
            "model_version": "v1",
            "ref_pred_mix": {"TruePositive": 0.4, "FalsePositive": 0.6},
            "features": [{"feature": "n_alerts", "psi": 0.02, "level": "ok"}],
            "daily": [{"day": "2026-12-16", "n": 150, "pred_mix": {"TruePositive": 1.0}}]}
    no_candidate = {"available": False, "detail": "no candidate model"}
    monkeypatch.setattr(httpx, "request", lambda m, u, headers, **kw: httpx.Response(
        200, json=no_candidate if u.endswith("/model/shadow") else body, request=httpx.Request(m, u)))
    md, rows = console.model_health("tok")
    assert "drift" in md and "0.310" in md and "production model v1" in md and rows == [["n_alerts", 0.02, "ok"]]
    assert "**Shadow:** no candidate model." in md
    assert "Retrain" not in md  # an older API without advice: nothing shown


def test_model_health_says_when_a_retrain_is_recommended(monkeypatch):
    health = {"n": 0, "hours": 24, "level": "too_few", "pred_psi": None, "pred_mix": {}, "model_version": "v1",
              "ref_pred_mix": {"TruePositive": 1.0}, "features": [], "daily": [],
              "retrain": {"recommended": False, "reasons": [], "new_labels": 12, "min_labels": 200}}
    def serve(body):
        monkeypatch.setattr(httpx, "request", lambda m, u, headers, **kw: httpx.Response(
            200, json={"available": False, "detail": "no candidate model"} if u.endswith("/model/shadow") else body,
            request=httpx.Request(m, u)))
        return console.model_health("tok")[0]
    assert "**Retrain:** not needed yet (12 of 200 new labels, no drift)." in serve(health)
    health["retrain"] = {"recommended": True, "new_labels": 200, "min_labels": 200,
                         "reasons": ["200 new labels from people since v1 became production", "drift: n_alerts PSI 0.31"]}
    assert ("**Retrain recommended:** 200 new labels from people since v1 became production; drift: n_alerts PSI 0.31"
            in serve(health))


def test_model_health_shows_the_shadow_comparison(monkeypatch):
    health = {"n": 0, "hours": 24, "level": "too_few", "pred_psi": None, "pred_mix": {}, "model_version": "v1",
              "ref_pred_mix": {"TruePositive": 1.0}, "features": [], "daily": []}
    shadow = {"available": True, "candidate": "v2", "production": "v1", "n": 230, "agreement": 0.9565,
              "route_changes": {"to_crew": 4, "to_fast_path": 6, "cases": ["7:3"]},
              "labelled": {"n": 12, "production_accuracy": 0.75, "candidate_accuracy": 0.8333},
              "gate": {"incidents": 230, "min_incidents": 200, "met": True}}
    monkeypatch.setattr(httpx, "request", lambda m, u, headers, **kw: httpx.Response(
        200, json=shadow if u.endswith("/model/shadow") else health, request=httpx.Request(m, u)))
    md, _ = console.model_health("tok")
    assert "Shadow: candidate v2 vs production v1" in md and "230 incident(s)" in md and "agree on 95.7%" in md
    assert "to the crew 4, to the fast path 6" in md and "v1 75.0%, v2 83.3% (12 labelled)" in md
    assert "200 needed: met" in md


def test_status_line_shows_the_shadow_candidate(monkeypatch):
    body = {"worker": {"stage": "running", "error": None, "model": "v1", "model_error": None, "shadow": "v2",
                       "shadow_error": None}, "jobs": {}, "cases": {}}
    monkeypatch.setattr(httpx, "request", lambda m, u, headers, **kw: httpx.Response(
        200, json=body, request=httpx.Request(m, u)))
    assert "**Shadow:** v2" in console.system_status("tok")


PROMO = {"candidate": "v2", "production": "v1", "ready": False, "rollback_to": None,
         "checks": [{"check": "test macro-F1 not below production", "ok": True, "detail": "v2 0.91 vs v1 0.9"},
                    {"check": "shadow-scored at least 200 live incidents", "ok": False, "detail": "12 of 200"}]}


def test_promotion_view_lists_each_check(monkeypatch):
    monkeypatch.setattr(httpx, "request", lambda m, u, headers, **kw: httpx.Response(
        200, json=PROMO, request=httpx.Request(m, u)))
    md, seen = console.promotion_view("tok")
    assert "Candidate v2: not ready to promote" in md and "pass: test macro-F1" in md and "FAIL: shadow" in md
    assert "12 of 200" in md and "Nothing to roll back to" in md and seen == PROMO


def test_promote_and_roll_back_send_the_versions_on_screen(monkeypatch):
    sent = []

    def fake(method, url, headers, **kw):
        sent.append((method, url, kw.get("json")))
        if url.endswith("/model/promote"):
            return httpx.Response(409, json={"detail": "not promoted: shadow"}, request=httpx.Request(method, url))
        return httpx.Response(200, json={"production": "v1", "previous": "v2"}, request=httpx.Request(method, url))
    monkeypatch.setattr(httpx, "request", fake)
    assert console.promote("tok", PROMO) == "Not promoted: 409: not promoted: shadow"
    assert sent[-1][1].endswith("/model/promote") and sent[-1][2] == {"version": "v2"}
    assert "Rolled back to v1" in console.roll_back("tok", PROMO | {"rollback_to": "v1"})
    assert sent[-1][1].endswith("/model/rollback") and sent[-1][2] == {"to": "v1"}
    assert "Refresh first" in console.promote("tok", {}) and "Refresh first" in console.roll_back("tok", PROMO)
    assert len(sent) == 2  # nothing sent without a version on screen
