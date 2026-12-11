import httpx
from streamlit.testing.v1 import AppTest

APP = "../src/triagecrew/console/app.py"
CASE = {"case_id": "1:2", "status": "awaiting_approval", "reason": None, "approvers_needed": 1, "updated_at": 0}
DETAIL = CASE | {"verdict": {"grade": "TruePositive", "confidence": 0.9, "summary": "bad sign-in",
                             "cited_evidence": ["ev:1:2:7"]},
                 "proposal": {"action": "contain_account", "target_col": "AccountUpn", "target_value": "A",
                              "reason": "r"},
                 "audit": [{"event": "routed_to_crew", "ts": 0, "case_id": "1:2",
                            "detail_json": '{"pred": "TruePositive", "p_TP": 0.9, "route": "crew"}'}],
                 "approvals": [], "actions": []}


def test_asks_for_a_token_first():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception and "token" in at.info[0].value


def test_shows_case_and_sends_the_token(monkeypatch):
    seen = []

    def fake(method, url, headers, **kw):
        seen.append((method, url, headers["Authorization"]))
        body = [CASE] if url.endswith("/cases") else DETAIL
        return httpx.Response(200, json=body, request=httpx.Request(method, url))
    monkeypatch.setattr(httpx, "request", fake)
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["token"] = "tok"
    at.run()
    assert not at.exception
    assert any("contain_account" in m.value for m in at.markdown)
    assert {h for *_, h in seen} == {"Bearer tok"}
    assert [b.label for b in at.button] == ["Approve", "Reject"]
