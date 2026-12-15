import httpx
import pytest

from triagecrew.console import app as console

CASE = {"case_id": "1:2", "status": "awaiting_approval", "reason": None, "approvers_needed": 1, "updated_at": 0}
DETAIL = CASE | {"verdict": {"grade": "TruePositive", "confidence": 0.9, "summary": "bad sign-in",
                             "cited_evidence": ["ev:1:2:7"]},
                 "proposal": {"action": "contain_account", "target_col": "AccountUpn", "target_value": "A", "reason": "r"},
                 "audit": [{"event": "routed_to_crew", "ts": 0, "case_id": "1:2",
                            "detail_json": '{"pred": "TruePositive", "p_TP": 0.9, "route": "crew"}'}],
                 "approvals": [], "actions": []}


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
    md = console.case_detail("tok", "1:2")
    assert "contain_account" in md and "bad sign-in" in md and "p(TP) 0.900" in md


def test_decisions_post_and_report_refusals(api):
    assert console.decide("tok", "1:2", True) == "Case 1:2 is now **actioned**."
    assert api[-1][0] == "POST" and api[-1][3] == {"approve": True}
    assert "Not allowed" in console.decide("viewer-tok", "1:2", False)


def test_no_call_without_token_or_with_a_malformed_case_id(api):
    assert "token" in console.case_detail("  ", "1:2")
    assert "org:incident" in console.decide("tok", "1:2/../x", True)
    assert api == []


def test_ui_builds():
    assert console.build() is not None


def test_system_status_line(monkeypatch):
    def fake(method, url, headers, **kw):
        body = {"worker": {"stage": "running", "error": None}, "jobs": {"queued": 3, "done": 5},
                "cases": {"auto_closed": 4, "awaiting_approval": 1}}
        return httpx.Response(200, json=body, request=httpx.Request(method, url))
    monkeypatch.setattr(httpx, "request", fake)
    line = console.system_status("tok")
    assert "running" in line and "queued 3" in line and "auto_closed 4" in line
