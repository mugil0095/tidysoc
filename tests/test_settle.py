"""One approval settles every case that waits for the same action, and for some days new ones too; one undo takes it back in all of
them: same_action(), settle() and undo() in crew/graph.py, approved_before() in worker.py."""

import json
import random

import pytest
from fastapi.testclient import TestClient

from tests.fakes import FakeStore
from tests.test_api import JWT, tok
from tests.test_crew_graph import CONTAIN, FINISH, TP, fails_once
from triagecrew.api import app as api
from triagecrew.api.app import GUEST
from triagecrew.crew import graph as crew
from triagecrew.crew.graph import settle, undo
from triagecrew.crew.store import DB_ERRORS, FOUND
from triagecrew.worker import COUNTS_S, SURE, approved_before, process

A, B, C = "1:2", "1:3", "1:4"


class Evidence(FakeStore):
    """An action on the cases in `far` needs two people."""

    def __init__(self, far):
        super().__init__()
        self.far = far

    def blast_radius(self, key, col, value):
        return {"distinct_devices": 5 if ":".join(key) in self.far else 1, "distinct_accounts": 1}


@pytest.fixture
def waiting(env, evidence, monkeypatch):
    """waiting(*cases, far=()) -> (client, case store, crew, come_in): cases that wait for an account to be contained;
    come_in(case) adds another one, to which the model gives this `chance` of being an attack."""
    monkeypatch.setenv("TRIAGECREW_JWT_KEY", JWT)

    def make(*wait, far=()):
        graph, cases, llm = env([], store=Evidence(far))

        def come_in(case, chance=0.4, status="awaiting_approval", **info):
            cited = {"cited_evidence": [f"ev:{case}:7"]}
            llm.script[:] = [FINISH, TP.model_copy(update=cited), CONTAIN.model_copy(update=cited)]
            cases.enqueue(tuple(case.split(":")), source="t")

            def model(key, features=False):
                return {"pred": TP.grade, "p_TP": chance, "route": "crew"} | info | ({"features": [1.0], "linked": []} if features else {})
            while job := cases.claim_job("w"):  # also those of attacks that people found since
                process(job, cases, model, graph, random.Random(0))
            assert cases.get(case)["status"] == status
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
    come_in("1:5")  # and so does the next one, as the model is not sure of it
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


def take_back(client, case, who="alice", role="approver"):
    return client.post(f"/cases/{case}/undo", headers=tok(who, role))


def test_an_undo_counts_in_every_case_in_which_the_action_stands(waiting):
    client, cases, _, come_in = waiting(A, B, "2:3")
    decide(client, page(client, A))
    come_in(C)
    for case in (C, "2:3"):  # approved by themselves: the same account, and another organisation's
        decide(client, page(client, case), "bob")
    assert page(client, B)["stands_in"] == [A, C]
    assert take_back(client, B, "carol").json() == {"status": "undone", "also": 2}
    assert {cases.get(case)["status"] for case in (A, B, C)} == {"undone"} and cases.get("2:3")["status"] == "actioned"
    assert told(cases, B, "undone") == [{"approver": "carol", "also": [A, C]}]
    assert told(cases, A, "undone") == told(cases, C, "undone") == [{"approver": "carol", "on": B}]
    assert page(client, A)["stands_in"] == []


def test_after_an_undo_every_case_waits_until_somebody_approves_the_action_again(waiting):
    client, cases, _, come_in = waiting(A)
    decide(client, page(client, A))
    come_in(B)
    assert take_back(client, A).json() == {"status": "undone", "also": 0} and untouched(cases, B)
    come_in(C, SURE)
    assert decide(client, page(client, B), same_action={}) == {"status": "actioned"}  # somebody may have got into the account again
    assert cases.get(A)["status"] == "undone" and untouched(cases, C)
    come_in("1:5", SURE, "actioned")
    assert told(cases, "1:5", "decision")[0]["on"] == B


def test_only_an_action_that_stands_can_be_undone(waiting):
    client, cases, *_ = waiting(A)
    seen = page(client, A)
    assert take_back(client, A).status_code == 409 and untouched(cases, A)
    decide(client, seen), take_back(client, A)
    assert take_back(client, A, "bob").json() == {"detail": "There is no action to undo: the case is undone."}
    assert told(cases, A, "undone") == [{"approver": "alice"}]
    assert "not recorded" in decide(client, seen, "bob")["detail"]  # this case is finished


def test_whoever_may_decide_on_a_case_may_undo_its_action_alone(waiting):
    client, cases, _, come_in = waiting(A, far=(A,))  # two people had to approve it
    come_in(mine := f"{cases.tenant_org('dora')}:5")
    for case, *who in ((A, "alice"), (A, "bob"), (mine, "dora", "uploader")):
        decide(client, page(client, case, *who), *who)
    assert [take_back(client, case, *who).status_code for case, *who in (
        (A, GUEST, "viewer"), (A, "carol", "analyst"), (A, "dora", "uploader"), (mine, "alice"))] == [403, 403, 403, 404]
    assert cases.get(A)["status"] == cases.get(mine)["status"] == "actioned"
    assert take_back(client, A, "carol").json() == take_back(client, mine, "dora", "uploader").json() == {"status": "undone", "also": 0}


@pytest.mark.parametrize("rejected", [False, True])
def test_an_undo_stops_an_approval_that_is_still_settling_other_cases(waiting, monkeypatch, rejected):
    client, cases, *_ = waiting(A, B, C)
    add = cases.add_action

    def meanwhile(case, *action):
        if case == B:
            cases.audit(A, "undone", approver="carol")  # tried, but the database failed then
            undo(cases, A, "bob")
            if rejected:
                cases.add_approval(B, "carol", "reject")
        return add(case, *action)
    monkeypatch.setattr(cases, "add_action", meanwhile)
    assert decide(client, page(client, A)) == {"status": "actioned", "also": 2}
    assert cases.get(A)["status"] == "undone" and untouched(cases, C)
    assert cases.get(B)["status"] == ("rejected" if rejected else "undone")
    assert told(cases, B, "undone") == ([] if rejected else [{"approver": "bob", "on": A}])


def test_nothing_is_undone_without_a_name_in_the_history(waiting, monkeypatch):
    client, cases, *_ = waiting(A, B)
    decide(client, page(client, A))
    fails_once(monkeypatch, cases, "_x", lambda sql, *_: "'undone'" in sql)
    with pytest.raises(DB_ERRORS):
        take_back(client, A)
    assert {cases.get(case)["status"] for case in (A, B)} == {"actioned"}
    assert told(cases, B, "undone") == [{"approver": "alice", "on": A}]  # tried
    assert take_back(client, A).json() == {"status": "undone", "also": 1}


def test_visitors_see_that_an_action_was_undone_but_not_by_whom(waiting):
    client, *_ = waiting(A, B)
    decide(client, page(client, A)), take_back(client, A)
    for case, detail in ((A, {"also": [B]}), (B, {"on": A})):
        seen = page(client, case, GUEST, "viewer")
        assert [json.loads(e["detail_json"]) for e in seen["audit"] if e["event"] == "undone"] == [detail]
        assert "alice" not in json.dumps(seen)


def test_an_undo_reaches_a_case_that_is_settled_at_that_very_moment(waiting, monkeypatch):
    client, cases, graph, _ = waiting(A, B)
    seen, real = page(client, A), cases.undo
    decide(client, seen, same_action={})

    def meanwhile(*undone):
        settle(graph, cases, A, seen["same_action"])
        real(*undone)
    monkeypatch.setattr(cases, "undo", meanwhile)
    assert take_back(client, A, "bob").json() == {"status": "undone", "also": 1}
    assert {cases.get(case)["status"] for case in (A, B)} == {"undone"}
    assert told(cases, B, "undone") == [{"approver": "bob", "on": A}]


def days_pass(cases, n):
    cases._x("UPDATE approvals SET ts = ts - ?", (n * 86400,))


def test_an_approval_also_settles_a_case_that_comes_in_later(waiting):
    client, cases, _, come_in = waiting(A)
    decide(client, page(client, A))
    come_in(B, SURE, "actioned")
    [given], [done] = cases.approvals(A), cases.actions(B)
    assert (done["action"], done["target_value"], done["approved_by"]) == ("contain_account", "A", "alice")
    assert told(cases, B, "decision") == [{"approver": "alice", "approve": True, "on": A, "since": given["ts"]}]
    come_in(C, SURE, "actioned")
    assert told(cases, C, "decision")[0]["on"] == A  # where she approved it, not B
    assert page(client, B)["stands_in"] == [A, C] and take_back(client, A).json() == {"status": "undone", "also": 2}


def test_an_approval_counts_for_a_week_whatever_it_has_settled_since(waiting):
    client, cases, _, come_in = waiting(A)
    decide(client, page(client, A))
    days_pass(cases, 6.9)
    come_in(B, SURE, "actioned")
    days_pass(cases, 0.2)  # more than a week since somebody decided, though B has its action only now
    come_in(C, SURE)
    assert COUNTS_S == 7 * 86400 and untouched(cases, C)


def test_a_later_case_waits_unless_the_model_or_a_person_is_sure_that_it_is_an_attack(waiting):
    client, cases, _, come_in = waiting(A)
    decide(client, page(client, A))
    come_in(B, SURE - .01)
    assert untouched(cases, B) and approved_before(cases, cases.get(B), {"p_TP": SURE}) == A
    cases.add_label(B, "BenignPositive", "carol", "analyst", "correction")  # while the agents were at work
    assert approved_before(cases, cases.get(B), {"p_TP": SURE}) is None
    cases.add_label(C, "TruePositive", "carol", "analyst", "correction")
    come_in(C, .1, "actioned")


def test_at_an_uploaders_organisation_only_a_person_can_be_sure_enough(waiting):
    client, cases, _, come_in = waiting(A)
    decide(client, page(client, A))
    come_in(B, .99, own_grades=50)
    assert untouched(cases, B)
    cases.add_label(C, "TruePositive", "dora", "uploader", "correction")
    come_in(C, .1, "actioned", own_grades=50)


def test_a_later_case_waits_if_it_involves_a_device_or_an_account_that_the_approved_one_did_not(waiting, evidence):
    def row(case, **seen):
        return dict(zip(("OrgId", "IncidentId"), case.split(":"))) | seen
    evidence([row(A, AccountUpn="A"), row(A, DeviceName="7"), row(B, AccountUpn="A", IpAddress="9"), row(C, AccountUpn="A", DeviceName="8"),
              row("1:5", AccountUpn="A"), row("1:5", AccountSid="5"), row("2:2", DeviceName="8", AccountSid="5"),
              row("1:6", DeviceName="7", AccountUpn="A")])
    client, cases, _, come_in = waiting(A)
    decide(client, page(client, A))
    come_in(B, SURE, "actioned")  # other addresses are nothing special
    come_in(C, SURE), come_in("1:5", SURE)
    assert untouched(cases, C) and untouched(cases, "1:5")
    come_in("1:6", SURE, "actioned")
    assert told(cases, "1:6", "decision")[0]["on"] == A  # B had no device
    decide(client, page(client, C), same_action={})
    come_in("1:7", SURE, "actioned")


def test_an_approval_counts_no_longer_once_its_case_has_got_alerts_that_nobody_has_seen(waiting):
    client, cases, _, come_in = waiting(A)
    cases.add_alerts({A: 1}), come_in(A)
    decide(client, page(client, A))  # with these in sight
    come_in(B, SURE, "actioned")
    assert cases.add_alerts({A: 1}) == [A]
    come_in(C, SURE, "actioned")
    assert told(cases, C, "decision")[0]["on"] == B  # everything in it was in the approved one
    cases.add_alerts({B: 1, C: 1})
    come_in("1:5", SURE)
    assert untouched(cases, "1:5")


def test_a_later_case_waits_if_a_person_graded_one_with_the_same_action_as_harmless(waiting):
    client, cases, _, come_in = waiting(A)
    decide(client, page(client, A))
    days_pass(cases, 8)
    come_in(B, SURE)
    decide(client, page(client, B))
    cases.add_label(A, "FalsePositive", "carol", "analyst", "correction")
    come_in(C, SURE)  # although somebody has approved it again for B
    cases.add_label(A, "TruePositive", "carol", "analyst", "correction")
    come_in("1:5", SURE, "actioned")


@pytest.mark.parametrize("other, action", [
    ("2:3", {}), (B, {"target_value": "B"}), (B, {"target_col": "AccountSid"}), (B, {"action": "block_indicator"})])
def test_an_approval_never_settles_a_later_case_that_asks_for_something_else(waiting, other, action):
    client, cases, _, come_in = waiting(A)
    decide(client, page(client, A))
    for column, value in action.items():
        cases._x(f"UPDATE actions SET {column} = ?", (value,))
    come_in(other, SURE)
    assert untouched(cases, other)


def test_a_later_case_that_needs_two_people_is_settled_only_if_two_have_approved(waiting):
    client, cases, _, come_in = waiting(A, far=(B, C, "1:5"))
    decide(client, page(client, A))
    cases.add_approval(A, "carol", "reject")  # at the same moment, but too late to stop it
    come_in(B, SURE)
    assert untouched(cases, B)
    decide(client, page(client, B)), decide(client, page(client, B), "bob")
    come_in(C, SURE, "actioned")
    assert cases.actions(C)[0]["approved_by"] == "alice,bob"
    assert [a["ts"] for a in cases.approvals(C)] == [a["ts"] for a in cases.approvals(B)]
    days_pass(cases, 6)
    cases._x("UPDATE approvals SET ts = ts - 2 * 86400 WHERE approver = 'alice'")
    come_in("1:5", SURE)  # only bob's still counts
    come_in("1:6", SURE, "actioned")
    assert cases.actions("1:6")[0]["approved_by"] == "bob"


def test_an_undo_reaches_a_later_case_that_is_settled_at_that_very_moment(waiting, monkeypatch):
    client, cases, _, come_in = waiting(A)
    decide(client, page(client, A))
    add = cases.add_action
    monkeypatch.setattr(cases, "add_action", lambda *a: undo(cases, A, "bob") and None or add(*a))
    come_in(B, SURE, "undone")
    assert told(cases, B, "undone") == [{"approver": "bob", "on": A}]


def test_a_later_case_is_settled_at_the_next_try_if_the_database_fails(waiting, monkeypatch):
    client, cases, _, come_in = waiting(A)
    decide(client, page(client, A))
    fails_once(monkeypatch, cases, "add_approval", lambda case, *_: case == B)
    with pytest.raises(DB_ERRORS):
        come_in(B, SURE)
    assert untouched(cases, B)
    cases._x("UPDATE jobs SET status = 'queued'")  # once the worker's lease has run out
    come_in(B, SURE, "actioned")


def test_visitors_see_that_an_earlier_approval_settled_a_case_but_not_whose(waiting):
    client, cases, _, come_in = waiting(A)
    decide(client, page(client, A))
    come_in(B, SURE, "actioned")
    seen = page(client, B, GUEST, "viewer")
    [detail] = [json.loads(e["detail_json"]) for e in seen["audit"] if e["event"] == "decision"]
    assert detail == {"approve": True, "on": A, "since": cases.approvals(A)[0]["ts"]} and "alice" not in json.dumps(seen)
