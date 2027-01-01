"""One approval settles every case that waits for the same action: same_action() and settle() in crew/graph.py."""

import json

import pytest
from fastapi.testclient import TestClient

from tests.fakes import FakeStore
from tests.test_api import JWT, tok
from tests.test_crew_graph import CONTAIN, FINISH, TP, fails_once
from triagecrew.api import app as api
from triagecrew.api.app import GUEST
from triagecrew.crew import graph as crew
from triagecrew.crew.graph import run_case, settle
from triagecrew.crew.store import FOUND

A, B, C = "1:2", "1:3", "1:4"


class Evidence(FakeStore):
    """An action on the cases in `far` needs two people."""

    def __init__(self, far):
        super().__init__()
        self.far = far

    def blast_radius(self, key, col, value):
        return {"distinct_devices": 5 if ":".join(key) in self.far else 1, "distinct_accounts": 1}


@pytest.fixture
def waiting(env, monkeypatch):
    """waiting(*cases, far=()) -> (client, case store, crew, come_in): cases that wait for an account to be contained;
    come_in(case) adds another one."""
    monkeypatch.setenv("TRIAGECREW_JWT_KEY", JWT)

    def make(*wait, far=()):
        graph, cases, llm = env([], store=Evidence(far))

        def come_in(case):
            cited, key = {"cited_evidence": [f"ev:{case}:7"]}, tuple(case.split(":"))
            llm.script += [FINISH, TP.model_copy(update=cited), CONTAIN.model_copy(update=cited)]
            cases.enqueue(key, source="t")
            assert run_case(graph, cases, key) == "awaiting_approval"
        for case in wait:
            come_in(case)
        return TestClient(api.create_app(cases, graph)), cases, graph, come_in
    return make


def page(client, case, who="alice", role="approver"):
    return client.get(f"/cases/{case}", headers=tok(who, role)).json()


def decide(client, seen, who="alice", role="approver", **other):
    """A click on the page that the person has `seen`."""
    body = {"approve": True, "proposal_id": seen["proposal_id"], "same_action": seen["same_action"]} | other
    return client.post(f"/cases/{seen['case_id']}/decision", json=body, headers=tok(who, role)).json()


def told(cases, case, event):
    return [json.loads(e["detail_json"]) for e in cases.audit_log(case) if e["event"] == event]


def untouched(cases, case):
    return cases.get(case)["status"] == "awaiting_approval" and cases.approvals(case) == cases.actions(case) == []


def test_one_approval_settles_every_case_that_waits_for_the_same_action(waiting):
    client, cases, *_ = waiting(A, B, C)
    seen = page(client, A)
    assert list(seen["same_action"]) == [B, C]
    assert decide(client, seen) == {"status": "actioned", "also": 2}
    for case in (A, B, C):
        [done] = cases.actions(case)
        assert cases.get(case)["status"] == "actioned"
        assert (done["action"], done["target_value"], done["approved_by"]) == ("contain_account", "A", "alice")
    assert told(cases, A, "decision") == [{"approver": "alice", "approve": True, "also": [B, C]}]
    assert told(cases, B, "decision") == [{"approver": "alice", "approve": True, "on": A}]
    assert {j["case_key"] for j in cases.jobs("queued") if j["reason"] == FOUND} == {A, B, C}  # each brings back closed ones
    assert cases.labels() == []  # nobody has graded them: no training labels
    assert page(client, A)["same_action"] == {}


def test_a_rejection_counts_only_for_its_own_case(waiting):
    client, cases, *_ = waiting(A, B)
    assert decide(client, page(client, A), approve=False) == {"status": "rejected"}
    assert untouched(cases, B) and told(cases, A, "decision") == [{"approver": "alice", "approve": False}]


def test_an_approval_reaches_only_the_cases_that_were_on_the_page(waiting):
    client, cases, _, come_in = waiting(A, B)
    seen = page(client, A)
    come_in(C)
    assert decide(client, seen) == {"status": "actioned", "also": 1}
    assert cases.get(B)["status"] == "actioned" and untouched(cases, C)
    come_in("1:5")  # and the next one asks again: the account may be free again by then
    assert list(page(client, C)["same_action"]) == ["1:5"]
    assert page(client, A)["same_action"] == {}  # nothing to approve there any more


@pytest.mark.parametrize("other, action", [
    ("2:3", {}), (B, {"target_value": "B"}), (B, {"target_col": "AccountSid"}), (B, {"action": "block_indicator"})])
def test_only_the_very_same_action_at_the_same_organisation_counts(waiting, other, action):
    client, cases, *_ = waiting(A, other)
    cases.update(other, proposal_json=CONTAIN.model_copy(update=action).model_dump_json())
    seen, claimed = page(client, A), {other: page(client, other)["proposal_id"]}
    assert seen["same_action"] == {}
    assert decide(client, seen, same_action=claimed) == {"status": "actioned"}  # whatever a client claims
    assert untouched(cases, other)


def test_a_case_that_needs_two_people_is_not_settled_by_one(waiting):
    client, cases, *_ = waiting(A, B, far=(B,))
    seen, claimed = page(client, A), {B: page(client, B)["proposal_id"]}
    assert seen["same_action"] == {} and list(page(client, B)["same_action"]) == [A]
    assert decide(client, seen, same_action=claimed) == {"status": "actioned"}
    assert untouched(cases, B)


def test_where_two_people_have_to_approve_nothing_is_settled_before_both_have(waiting):
    client, cases, *_ = waiting(A, B, C, far=(A, B))
    for _ in range(2):  # the page asks for a second click when no answer comes
        assert decide(client, page(client, A)) == {"status": "awaiting_approval"}
    assert untouched(cases, B) and untouched(cases, C)
    assert decide(client, page(client, A), "bob") == {"status": "actioned", "also": 2}
    assert [d.get("also") for d in told(cases, A, "decision")] == [None, None, [B, C]]  # bob could have rejected it
    assert {a["approver"] for a in cases.approvals(B)} == {"alice", "bob"} and cases.actions(B)
    assert cases.actions(C)[0]["approved_by"] == "bob"  # one is enough there: the one whose page listed it


def test_a_proposal_that_changed_since_the_page_was_opened_waits_on(waiting):
    client, cases, graph, _ = waiting(A, B)
    seen = page(client, A)
    cases.update(B, proposal_json=CONTAIN.model_copy(update={"reason": "new alerts"}).model_dump_json())
    assert decide(client, seen) == {"status": "actioned"} and untouched(cases, B)  # changed before the click
    settle(graph, cases, A, seen["same_action"])  # after it, while the others were being settled
    assert untouched(cases, B)


def test_what_somebody_else_decided_in_the_meantime_stands(waiting):
    client, cases, graph, _ = waiting(A, B, C)
    seen = page(client, A)
    decide(client, page(client, B), "bob", approve=False)
    assert decide(client, seen) == {"status": "actioned", "also": 1}  # before the click
    settle(graph, cases, A, seen["same_action"])  # after it, while the others were being settled
    assert cases.get(B)["status"] == "rejected" and cases.actions(B) == []
    assert not any(told(cases, case, "decision_ignored") for case in (B, C))  # no puzzling lines in their histories


def test_a_rejection_in_the_last_moment_keeps_the_others_waiting(waiting, monkeypatch):
    client, cases, *_ = waiting(A, B)
    add = cases.add_action
    monkeypatch.setattr(cases, "add_action", lambda *a: cases.add_approval(A, "bob", "reject") and add(*a))
    assert decide(client, page(client, A)) == {"status": "rejected"} and untouched(cases, B)


def test_a_case_that_a_person_graded_as_harmless_needs_its_own_look(waiting):
    client, cases, *_ = waiting(A, B)
    cases.add_label(B, "BenignPositive", "carol", "analyst", "correction")
    assert page(client, A)["same_action"] == {}
    cases.add_label(B, "TruePositive", "carol", "analyst", "correction")
    assert list(page(client, A)["same_action"]) == [B]


def test_a_case_whose_investigation_was_cut_off_is_investigated_again(waiting):
    client, cases, *_ = waiting(A)
    cases.create(B, *B.split(":"))  # the crew's state was never saved
    cases.update(B, status="awaiting_approval", approvers_needed=1, proposal_json=CONTAIN.model_dump_json())
    assert decide(client, page(client, A)) == {"status": "actioned", "also": 1}
    assert cases.get(B)["status"] == "investigating" and cases.approvals(B) == cases.actions(B) == []
    assert B in {j["case_key"] for j in cases.jobs("queued")}


def test_a_database_failure_leaves_the_others_waiting(waiting, monkeypatch):
    client, cases, *_ = waiting(A, B, C)
    fails_once(monkeypatch, cases, "add_approval", lambda case, *_: case == B)
    assert decide(client, page(client, A))["status"] == "actioned"
    assert untouched(cases, B) and untouched(cases, C)
    assert decide(client, page(client, B)) == {"status": "actioned", "also": 1}
    assert cases.get(C)["status"] == "actioned"


def test_visitors_see_which_cases_were_settled_together_but_no_names(waiting):
    client, *_ = waiting(A, B)
    assert list(page(client, A, GUEST, "viewer")["same_action"]) == [B]
    decide(client, page(client, A))
    for case, detail in ((A, {"approve": True, "also": [B]}), (B, {"approve": True, "on": A})):
        seen = page(client, case, GUEST, "viewer")
        assert [json.loads(e["detail_json"]) for e in seen["audit"] if e["event"] == "decision"] == [detail]
        assert "alice" not in json.dumps(seen)


def test_uploaders_settle_their_own_cases(waiting):
    client, cases, _, come_in = waiting()
    mine, more = (f"{cases.tenant_org('alice')}:{n}" for n in (5, 6))
    come_in(mine), come_in(more)
    assert decide(client, page(client, mine, role="uploader"), role="uploader") == {"status": "actioned", "also": 1}
    assert cases.get(more)["status"] == "actioned"


def test_one_click_settles_only_as_many_as_a_request_can_name(waiting, monkeypatch):
    client, cases, *_ = waiting(A, B, C)
    monkeypatch.setattr(crew, "SAME_AT_ONCE", 1)
    assert decide(client, page(client, A)) == {"status": "actioned", "also": 1}
    assert cases.get(B)["status"] == "actioned" and untouched(cases, C)
    monkeypatch.undo()
    longest = {f"{10**15 - 1}:{10**15 - n}": "f" * 16 for n in range(1, crew.SAME_AT_ONCE + 1)}
    sent = json.dumps({"approve": True, "proposal_id": "f" * 16, "same_action": longest}, separators=(",", ":"))
    assert len(longest) >= 100 and len(sent) <= api.MAX_BODY
