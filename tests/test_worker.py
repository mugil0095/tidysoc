import json
import random
import sqlite3
import threading
import time
from types import SimpleNamespace

import httpx
import openai
import psycopg
import psycopg_pool
import pytest

from tests.fakes import FakeGuardClient, FakeStore, decide
from tests.test_crew_graph import BP, CONTAIN, FINISH, TP
from tests.test_tools import _row
from triagecrew.crew.graph import NotCounted, case_summary, run_case
from triagecrew.crew.graph import decide as graph_decide
from triagecrew.crew.store import (
    ACTIVITY,
    FIRST_UPLOAD_ORG,
    FOUND,
    GRADED,
    LEARN_AT,
    LINKED,
    NEW_ALERTS,
    OWN_GRADES,
    SIMILAR,
    UNSURE,
    CaseStore,
)
from triagecrew.llm.client import LLMUnavailable
from triagecrew.worker import ASK_FROM, ProductionModel, ShadowModel, process, run

pytestmark = pytest.mark.usefixtures("evidence")


def info_for(fast_keys, linked=()):
    """`linked`: cases that share an alert; each is told the others."""
    def info(key, features=False):
        case = f"{key[0]}:{key[1]}"
        fast = case in fast_keys
        return {"pred": "BenignPositive" if fast else "TruePositive", "p_TP": 0.01 if fast else 0.99,
                "route": "fast_path" if fast else "crew"} | (
            {"features": [1.0, 2.0], "linked": [c for c in linked if case in linked and c != case]} if features else {})
    return info


def test_fast_path_never_calls_the_llm(env):
    graph, cases, llm = env([])
    keys = {f"1:{i}" for i in range(20)}
    for k in keys:
        cases.enqueue(tuple(k.split(":")), "replay")
    while (job := cases.claim_job("w")):
        assert process(job, cases, info_for(keys), graph, rng=random.Random(0)) == "auto_closed"
    assert llm.calls == 0 and len(cases.list_cases("auto_closed")) == 20 and not cases.jobs("queued")


def test_people_check_2_percent_of_what_closes_without_them(env):
    graph, cases, _ = env([step for i in range(0, 300, 3) for step in (
        FINISH, BP.model_copy(update={"cited_evidence": [f"ev:1:{i}:7"]}))])
    keys, rng = [f"1:{i}" for i in range(300)], random.Random(0)
    p = {k: random.Random(k).random() / (4 if i % 3 == 0 else 100) for i, k in enumerate(keys)}
    by_model = info_for({k for i, k in enumerate(keys) if i % 3})  # every third goes to the agents, who close it
    for k in keys:
        cases.enqueue(tuple(k.split(":")), "replay")
        process(cases.claim_job("w"), cases, lambda key, features=False: by_model(key, features) | {
            "pred": BP.grade, "p_TP": p[":".join(key)]}, graph, rng=rng)
    assert {s: len(cases.list_cases(s)) for s in ("auto_closed", "closed_no_action")} == {
        "auto_closed": 200, "closed_no_action": 100}
    r = random.Random(0)
    at_random = {k for k in keys if r.random() < 0.01}
    least_sure = {max(keys[i:i + 100], key=p.get) for i in (0, 100, 200)}
    assert {c["case_id"] for c in cases.spot_checks()} == at_random | least_sure and at_random - least_sure


def test_uploaded_cases_are_not_spot_checked(env):  # nobody but the uploader sees them, and they grade some anyway
    graph, cases, _ = env([FINISH, BP9])
    cases.enqueue((NEW, "9"), "upload:alice")
    assert process(cases.claim_job("w"), cases, says(BP.grade), graph, random.Random(0), spot_rate=1) == "closed_no_action"
    assert cases.spot_checks() == []


def test_quota_defers_crew_job_fast_path_keeps_flowing_and_retry_works(env):
    graph, cases, llm = env([LLMUnavailable("quota"), FINISH, TP, CONTAIN])
    info = info_for({"1:9"})
    crew_job = cases.claim_job("w") if cases.enqueue(("1", "2"), "replay") else None
    assert process(crew_job, cases, info, graph, rng=random.Random(1), defer_s=0) == "deferred"
    assert cases.jobs("deferred")[0]["reason"] == "llm_unavailable"
    cases.enqueue(("1", "9"), "replay")
    jobs = [cases.claim_job("w"), cases.claim_job("w")]
    assert sorted(process(j, cases, info, graph, rng=random.Random(1)) for j in jobs) == \
        ["auto_closed", "awaiting_approval"]  # the deferred crew case ran again and finished
    assert {j["status"] for j in cases.jobs()} == {"done"}


def test_unexpected_error_escalates_the_case_and_fails_the_job(env):
    graph, cases, _ = env([])
    cases.enqueue(("3", "4"), "replay")

    def broken(key, features=False):
        raise RuntimeError("scorer down")
    assert process(cases.claim_job("w"), cases, broken, graph, rng=random.Random(0)) == "failed"
    assert cases.get("3:4")["status"] == "escalated" and cases.get("3:4")["reason"] == "worker_error"
    assert cases.jobs("failed")[0]["reason"] == "RuntimeError"


def test_a_deferred_case_that_now_takes_the_fast_path_is_closed(env):
    graph, cases, _ = env([LLMUnavailable("quota")])
    cases.enqueue(("1", "2"), "replay")
    assert process(cases.claim_job("w"), cases, info_for(set()), graph, rng=random.Random(0), defer_s=0) == "deferred"
    assert process(cases.claim_job("w"), cases, info_for({"1:2"}), graph, rng=random.Random(0)) == "auto_closed"
    assert cases.get("1:2")["status"] == "auto_closed"


def test_each_scored_incident_is_kept_for_drift_but_not_in_the_audit(env):
    graph, cases, _ = env([])
    cases.enqueue(("1", "2"), "replay")
    assert process(cases.claim_job("w"), cases, info_for({"1:2"}), graph, rng=random.Random(0)) == "auto_closed"
    [row] = cases.scored(since=0)
    assert (row["case_id"], row["pred"], row["features"]) == ("1:2", "BenignPositive", [1.0, 2.0])
    assert all("features" not in e["detail_json"] for e in cases.audit_log("1:2"))


def test_worker_switches_to_a_promoted_model_and_a_restart_lands_on_it(env):
    from triagecrew.worker import ProductionModel

    graph, cases, _ = env([])
    cases.register_model("v1", "models/v1", {}, stage="production")
    cases.register_model("v2", "models/v2", {})
    loaded = []

    def load(path):
        loaded.append(path.name)
        return info_for({"1:1", "1:2"})
    model = ProductionModel(cases, load)
    cases.enqueue(("1", "1"), "replay")
    process(cases.claim_job("w"), cases, model, graph, rng=random.Random(0))
    assert cases.set_production("v2", "root")
    model.refresh()
    cases.enqueue(("1", "2"), "replay")
    process(cases.claim_job("w"), cases, model, graph, rng=random.Random(0))
    assert [(r["case_id"], r["version"]) for r in cases.scored(since=0)] == [("1:1", "v1"), ("1:2", "v2")]
    assert json.loads(cases.audit_log("1:2")[-1]["detail_json"])["model_version"] == "v2"
    assert ProductionModel(cases, load).version == "v2" and loaded == ["v1", "v2", "v2"]  # restart
    assert [e["event"] for e in cases.audit_log("model:v2")] == ["model_loaded", "model_loaded"]


def test_a_model_that_fails_to_load_is_not_used_or_retried(env):
    from triagecrew.worker import ModelLoadError, ProductionModel

    graph, cases, _ = env([])
    cases.register_model("v1", "models/v1", {}, stage="production")
    cases.register_model("v2", "models/v2", {})
    tries = []

    def load(path):
        tries.append(path.name)
        if path.name == "v2":
            raise RuntimeError("model scores differ from training")
        return info_for(set())
    model = ProductionModel(cases, load)
    cases.set_production("v2", "root")
    model.refresh()
    model.refresh()
    assert model.version == "v1" and "v2" in model.error and "scores differ" in model.error
    assert tries == ["v1", "v2"]  # not reloaded every check
    assert cases.audit_log("model:v2")[-1]["event"] == "model_load_failed"
    with pytest.raises(ModelLoadError, match="could not load v2: RuntimeError: model scores differ"):  # nothing to keep
        ProductionModel(cases, load)


NEW = str(FIRST_UPLOAD_ORG)  # an uploader's organisation
CITED = {"cited_evidence": [f"ev:{NEW}:9:7"]}
TP9, BP9, CONTAIN9 = (x.model_copy(update=CITED) for x in (TP, BP, CONTAIN))


def says(pred, own_grades=LEARN_AT[0]):
    return lambda key, features=False: {"pred": pred, "p_TP": 0.9 if pred == TP.grade else 0.1, "route": "crew",
                                        "own_grades": own_grades} | ({"features": [1.0], "linked": []} if features else {})


def work(cases, graph, model, reason=None):
    """The worker takes case 9 of the new organisation, queued for `reason`."""
    cases.enqueue((NEW, "9"), "upload:alice")
    if reason:
        assert cases.run_again(f"{NEW}:9", reason)
    return process(cases.claim_job("w"), cases, model, graph, rng=random.Random(0))


def test_a_case_graded_again_with_the_same_grade_stays_as_it_is(env):
    graph, cases, llm = env([FINISH, TP9, CONTAIN9])
    assert work(cases, graph, says(TP.grade, own_grades=0)) == "awaiting_approval"
    before, calls = cases.get(f"{NEW}:9"), llm.calls
    assert work(cases, graph, says(TP.grade), OWN_GRADES) == "awaiting_approval"
    assert cases.get(f"{NEW}:9") == before and llm.calls == calls  # the proposal on somebody's screen still counts
    last = cases.audit_log(f"{NEW}:9")[-1]
    assert last["event"] == "graded_again" and json.loads(last["detail_json"])["own_grades"] == LEARN_AT[0]
    assert cases.gradings()[f"{NEW}:9"]["own_grades"] == LEARN_AT[0] and not cases.jobs("queued")
    assert decide(graph, cases, f"{NEW}:9", "alice", approve=True) == "actioned"


def test_a_new_grade_starts_the_case_over(env):
    graph, cases, _ = env([FINISH, TP9, CONTAIN9, FINISH, BP9, FINISH, TP9, CONTAIN9])
    case = f"{NEW}:9"
    assert work(cases, graph, says(TP.grade, own_grades=0)) == "awaiting_approval"
    seen = case_summary(cases, case)["proposal_id"]
    assert work(cases, graph, says(BP.grade), OWN_GRADES) == "closed_no_action"
    assert cases.get(case)["proposal_json"] is None and case_summary(cases, case)["verdict"]["grade"] == BP.grade
    with pytest.raises(NotCounted):
        graph_decide(graph, cases, case, "alice", True, seen)  # the old proposal, still open in a browser
    assert work(cases, graph, says(TP.grade), OWN_GRADES) == "awaiting_approval"
    assert decide(graph, cases, case, "alice", approve=True) == "actioned"
    assert [e["event"] for e in cases.audit_log(case)].count("graded_again") == 2


def test_a_case_that_starts_over_during_an_outage_does_not_show_its_old_verdict(env):
    graph, cases, _ = env([FINISH, TP9, CONTAIN9, LLMUnavailable("quota")])
    assert work(cases, graph, says(TP.grade, own_grades=0)) == "awaiting_approval"
    assert work(cases, graph, says(BP.grade), OWN_GRADES) == "deferred"
    case = case_summary(cases, f"{NEW}:9")
    assert (case["status"], case["verdict"], case["proposal"]) == ("escalated", None, None)


def test_new_alerts_start_a_finished_case_over_whatever_the_grade(env):
    graph, cases, llm = env([FINISH, BP9, FINISH, BP9])
    assert work(cases, graph, says(BP.grade)) == "closed_no_action"
    calls = llm.calls
    assert work(cases, graph, says(BP.grade), NEW_ALERTS) == "closed_no_action" and llm.calls == 2 * calls
    [again] = [json.loads(e["detail_json"]) for e in cases.audit_log(f"{NEW}:9") if e["event"] == "graded_again"]
    assert again["because"] == NEW_ALERTS


@pytest.mark.parametrize("answers, status", [([FINISH, TP9, CONTAIN9], "awaiting_approval"),
                                             ([FINISH, TP, CONTAIN], "escalated")])  # cites what is not in the case
def test_new_alerts_never_take_a_case_away_from_the_person_it_waits_for(env, answers, status):
    graph, cases, llm = env(answers * 2)
    assert work(cases, graph, says(TP.grade)) == status
    before, calls = cases.get(f"{NEW}:9"), llm.calls
    assert work(cases, graph, says(BP.grade), NEW_ALERTS) == status  # harmless noise must not close it
    assert cases.get(f"{NEW}:9")["proposal_json"] == before["proposal_json"] and llm.calls == calls
    assert work(cases, graph, says(TP.grade), NEW_ALERTS) == status and llm.calls == 2 * calls


def test_alerts_that_arrive_during_an_investigation_start_the_case_over_once(env, monkeypatch):
    import triagecrew.worker as worker

    graph, cases, _ = env([FINISH, BP9, FINISH, TP9, CONTAIN9])

    def meanwhile(*a):
        assert cases.add_alerts({f"{NEW}:9": 2}) == [] and not cases.jobs("queued")  # the worker still has it
        return run_case(*a)
    monkeypatch.setattr(worker, "run_case", meanwhile)
    assert work(cases, graph, says(BP.grade)) == "closed_no_action"
    [job] = cases.jobs("queued")
    assert (job["case_key"], job["reason"]) == (f"{NEW}:9", NEW_ALERTS)
    monkeypatch.setattr(worker, "run_case", run_case)
    assert process(cases.claim_job("w"), cases, says(TP.grade), graph, rng=random.Random(0)) == "awaiting_approval"
    assert not cases.jobs("queued")


@pytest.mark.parametrize("outage", [False, True])
def test_a_graded_incident_that_still_waits_is_investigated_with_its_new_alerts(env, outage):
    graph, cases, _ = env([LLMUnavailable("quota")] * outage + [FINISH, BP9])
    cases.enqueue((NEW, "9"), "upload:alice")
    if outage:
        assert process(cases.claim_job("w"), cases, says(BP.grade), graph, random.Random(0), defer_s=0) == "deferred"
    cases.add_label(f"{NEW}:9", BP.grade, "alice", "uploader", "correction")
    assert cases.add_alerts({f"{NEW}:9": 1}) == []
    assert process(cases.claim_job("w"), cases, says(BP.grade), graph, rng=random.Random(0)) == "closed_no_action"
    assert not cases.jobs("queued")


def test_new_alerts_for_a_case_that_waits_to_be_graded_again_are_not_passed_over(env):
    graph, cases, llm = env([FINISH, BP9, FINISH, BP9])
    assert work(cases, graph, says(BP.grade, own_grades=0)) == "closed_no_action"
    calls = llm.calls
    assert cases.run_again(f"{NEW}:9", OWN_GRADES) and cases.add_alerts({f"{NEW}:9": 1}) == []
    assert process(cases.claim_job("w"), cases, says(BP.grade), graph, rng=random.Random(0)) == "closed_no_action"
    assert llm.calls == 2 * calls and not cases.jobs("queued")


@pytest.mark.parametrize("reason", [OWN_GRADES, NEW_ALERTS])
@pytest.mark.parametrize("touched", ["graded", "half approved", "rejected", "stopped by the safety check"])
def test_a_case_a_person_or_the_safety_check_has_dealt_with_is_never_started_over(env, touched, reason):
    guard = FakeGuardClient(bad=("sign-in",)) if touched == "stopped by the safety check" else None
    graph, cases, llm = env([FINISH, TP9, CONTAIN9], store=FakeStore(devices=5), guard_client=guard)
    case = f"{NEW}:9"
    status = work(cases, graph, says(TP.grade, own_grades=0))
    if touched == "graded":
        cases.add_label(case, TP.grade, "alice", "uploader", "correction")
    elif touched != "stopped by the safety check":
        status = decide(graph, cases, case, "alice", approve=touched == "half approved")
    before, calls = cases.get(case), llm.calls
    assert work(cases, graph, says(BP.grade), reason) == status == before["status"]
    after = cases.get(case)
    assert {k: after[k] for k in ("status", "reason", "proposal_json")} == {
        k: before[k] for k in ("status", "reason", "proposal_json")} and llm.calls == calls
    assert cases.approvals(case) == [] or status in ("awaiting_approval", "rejected")
    # what the model says now is kept for the comparison with people, and the grade it acted on stays on the page
    last = cases.audit_log(case)[-1]
    assert (last["event"], json.loads(last["detail_json"])["pred"]) == ("compared", BP.grade)
    assert cases.gradings()[case]["pred"] == TP.grade


def test_after_the_last_step_the_model_is_compared_with_every_grade_given_before(env):
    graph, cases, llm = env([FINISH, TP9, CONTAIN9])
    org = cases.tenant_org("alice")
    assert str(org) == NEW
    asked = []

    def model(key, features=False):
        grades = cases.history(key)["grades"]
        asked.append(key[1] in grades)
        return says(BP.grade, own_grades=len(grades))(key, features)

    def run():
        return [process(job, cases, model, graph, rng=random.Random(0)) for job in iter(lambda: cases.claim_job("w"), None)]
    for i in range(LEARN_AT[-1]):  # scored when the model knew little, then closed, then graded here
        cases.enqueue((NEW, str(i)), "upload:alice")
        cases.create(f"{NEW}:{i}", NEW, str(i))
        cases.update(f"{NEW}:{i}", status="closed_no_action")
        cases.audit(f"{NEW}:{i}", "routed_to_crew", pred=TP.grade, own_grades=0)
        cases.finish_job(cases.claim_job("w")["job_id"], "done")
    cases.record_grades({f"{NEW}:9": TP.grade}, "alice", "uploader", "correction")
    assert run() == ["awaiting_approval"]  # the agents found an action for the attack
    before, calls = cases.list_cases(), llm.calls
    for i in {*range(LEARN_AT[-1])} - {9}:  # faster than the worker, which has most of them in its queue since the fifth
        assert cases.agreement(org)["compared"] == 0
        cases.record_grades({f"{NEW}:{i}": BP.grade}, "alice", "uploader", "correction")
        cases.grade_again(org)
    assert sorted(run()) == ["awaiting_approval"] + ["closed_no_action"] * (LEARN_AT[-1] - 1)
    assert cases.agreement(org) == {"compared": LEARN_AT[-1], "same": LEARN_AT[-1] - 1, "attacks": 1, "found": 0}
    assert cases.list_cases() == before and llm.calls == calls and not cases.jobs("queued")  # compared, nothing else
    assert not any(asked)  # it never knew the grade it is compared with


def test_a_grade_that_reaches_the_last_step_while_a_graded_case_is_scored_is_not_missed(env):
    graph, cases, _ = env([])

    def grade(*incidents):
        for i in incidents:
            cases.add_label(f"{NEW}:{i}", BP.grade, "alice", "uploader", "correction")

    def model(key, features=False):
        info = says(BP.grade, own_grades=len(cases.history(key)["grades"]))(key, features)
        grade(LEARN_AT[-1])  # the last one that was missing
        return info
    grade(*range(LEARN_AT[-1] - 1))
    cases.create(f"{NEW}:9", NEW, "9", status="closed_by_person")
    work(cases, graph, model, OWN_GRADES)
    assert cases.agreement(FIRST_UPLOAD_ORG)["compared"] == 0 and len(cases.jobs("queued")) == 1
    work(cases, graph, model)
    assert cases.agreement(FIRST_UPLOAD_ORG)["compared"] == 1 and not cases.jobs("queued")


def test_grades_that_arrive_during_an_investigation_reach_that_case_too(env, monkeypatch):
    import triagecrew.worker as worker

    graph, cases, _ = env([FINISH, TP9, CONTAIN9, FINISH, BP9])

    def meanwhile(*a):
        for i in range(LEARN_AT[0]):
            cases.add_label(f"{NEW}:{i}", BP.grade, "alice", "uploader", "correction")
        return run_case(*a)
    monkeypatch.setattr(worker, "run_case", meanwhile)
    assert work(cases, graph, says(TP.grade, own_grades=0)) == "awaiting_approval"
    [job] = cases.jobs("queued")
    assert (job["case_key"], job["reason"]) == (f"{NEW}:9", OWN_GRADES)
    monkeypatch.setattr(worker, "run_case", run_case)
    assert process(cases.claim_job("w"), cases, says(BP.grade), graph, rng=random.Random(0)) == "closed_no_action"
    assert not cases.jobs("queued")


def test_both_models_get_an_uploaders_own_grades_but_never_the_cases_own_or_for_guide(env):
    graph, cases, _ = env([])
    cases.register_model("v1", "models/v1", {}, stage="production")
    asked = []

    def load(path):
        return lambda key, features=False, **kw: asked.append((key, kw)) or info_for({"1:3"})(key, features)
    model, shadow = ProductionModel(cases, load), FakeShadow()
    for case, grade in ((f"{NEW}:9", "TruePositive"), (f"{NEW}:8", "FalsePositive"), ("1:2", "TruePositive")):
        cases.add_label(case, grade, "alice", "analyst", "correction")
    shadow.info = load(None)
    for key in ((NEW, "9"), ("1", "3")):
        cases.enqueue(key, "x")
        process(cases.claim_job("w"), cases, model, graph, rng=random.Random(0), shadow=shadow)
    assert asked[:2] == [((NEW, "9"), {"grades": {"8": "FalsePositive"}})] * 2 and asked[-2:] == [(("1", "3"), {})] * 2


def take(cases, graph, model, key=("1", "2")):
    """The worker takes the case, queued by a replay or again since."""
    cases.enqueue(key, "replay")
    return process(cases.claim_job("w"), cases, model, graph, rng=random.Random(0))


def test_an_attack_a_person_finds_among_the_closed_cases_gets_an_action_to_approve(env):
    graph, cases, llm = env([FINISH, BP, CONTAIN])  # the agents would close it too
    model = info_for({"1:2"})
    assert take(cases, graph, model) == "auto_closed" and llm.calls == 0
    cases.add_label("1:2", TP.grade, "carol", "analyst", "spot_check")
    cases.attack_found("1:2")
    assert take(cases, graph, model) == "awaiting_approval" and not cases.jobs("queued")
    assert decide(graph, cases, "1:2", "alice", approve=True) == "actioned"
    before = cases.get("1:2"), cases.audit_log("1:2")
    assert take(cases, graph, model) == "actioned" and llm.calls == 3  # this time only for its linked cases
    assert (cases.get("1:2"), cases.audit_log("1:2")) == before and not cases.jobs("queued")


@pytest.mark.parametrize("waits", ["for the worker", "for the LLM"])
def test_a_person_can_call_an_incident_an_attack_before_the_agents_have_looked(env, waits):
    graph, cases, llm = env([LLMUnavailable("quota")] * (waits == "for the LLM") + [FINISH, BP, CONTAIN])
    if waits == "for the LLM":
        assert take(cases, graph, info_for(set())) == "deferred"
    cases.add_label("1:2", TP.grade, "carol", "analyst", "correction")
    cases.attack_found("1:2")
    assert take(cases, graph, info_for({"1:2"})) == "awaiting_approval" and not cases.jobs("queued")


@pytest.mark.parametrize("answers, model", [([FINISH, BP], info_for(set())), ([], info_for({"1:2"}))])
def test_a_persons_grade_that_arrives_while_the_worker_closes_the_case_is_not_lost(env, answers, model):
    graph, cases, _ = env(answers + [FINISH, TP, CONTAIN])
    finish = cases.finish_job

    def meanwhile(*a):
        cases.finish_job = finish
        cases.add_label("1:2", TP.grade, "carol", "analyst", "correction")
        cases.attack_found("1:2")
        assert not cases.jobs("queued")  # the worker still has it
        finish(*a)
    cases.finish_job = meanwhile
    take(cases, graph, model)
    assert [j["reason"] for j in cases.jobs("queued")] == [FOUND] and cases.get("1:2")["status"] == "investigating"
    assert take(cases, graph, model) == "awaiting_approval" and not cases.jobs("queued")


def test_closed_cases_that_share_an_alert_with_a_found_attack_are_handed_to_a_person(env):
    graph, cases, llm = env([])
    model = info_for({"1:2", "1:3", "1:4", "1:5"}, linked=["1:2", "1:3", "1:4"])
    for i in "2345":
        assert take(cases, graph, model, ("1", i)) == "auto_closed"
    cases.add_label("1:4", BP.grade, "carol", "analyst", "spot_check")  # a person has looked at this one
    cases.add_action("1:2", "contain_account", "AccountUpn", "A", "alice")
    cases.update("1:2", status="actioned")
    cases.attack_found("1:2")
    assert take(cases, graph, model) == "actioned" and llm.calls == 0
    assert {c["case_id"]: (c["status"], c["reason"]) for c in cases.list_cases()} == {
        "1:2": ("actioned", f"model:{BP.grade}"), "1:3": ("escalated", LINKED),
        "1:4": ("auto_closed", f"model:{BP.grade}"), "1:5": ("auto_closed", f"model:{BP.grade}")}
    assert json.loads(cases.audit_log("1:3")[-1]["detail_json"])["attack"] == "1:2"
    assert not cases.jobs("queued") and all("linked\"" not in e["detail_json"] for e in cases.audit_log("1:2"))


def test_a_case_that_an_earlier_approval_settles_brings_closed_ones_back_like_any_other_attack(env):
    cited = {"cited_evidence": ["ev:1:3:7"]}
    model = info_for({"1:4"}, linked=["1:3", "1:4"])
    graph, cases, _ = env([FINISH, TP.model_copy(update=cited), CONTAIN.model_copy(update=cited)])
    cases.create("1:2", "1", "2", "actioned")
    cases.add_approval("1:2", "alice", "approve")
    cases.add_action("1:2", "contain_account", "AccountUpn", "A", "alice")
    assert take(cases, graph, model, ("1", "4")) == "auto_closed"
    assert take(cases, graph, model, ("1", "3")) == "actioned"
    assert cases.get("1:4")["reason"] == LINKED and {j["status"] for j in cases.jobs()} == {"done"}


def test_an_undone_action_brings_no_closed_case_back_unless_a_person_grades_it_as_an_attack(env):
    graph, cases, _ = env([])
    model = info_for({"1:2", "1:3"}, linked=["1:2", "1:3"])
    for i in "23":
        assert take(cases, graph, model, ("1", i)) == "auto_closed"
    cases.add_approval("1:2", "alice", "approve")
    cases.add_action("1:2", "contain_account", "AccountUpn", "A", "alice")
    cases.attack_found("1:2")
    cases.update("1:2", status="undone")  # before the worker got to it
    assert take(cases, graph, model) == "undone" and cases.get("1:3")["status"] == "auto_closed"
    cases.record_grades({"1:2": TP.grade}, "carol", "analyst", "correction")
    assert take(cases, graph, model) == "undone" and cases.get("1:3")["reason"] == LINKED


@pytest.mark.parametrize("answers", [[], [FINISH, BP]])
def test_an_incident_that_shares_an_alert_with_a_found_attack_does_not_close_by_itself(env, answers):
    graph, cases, llm = env(answers)
    cases.add_label("1:3", TP.grade, "carol", "analyst", "correction")
    route = info_for({"1:2"}, linked=["1:2", "1:3"])
    model = (lambda key, features=False: route(key, features) | {"route": "crew"}) if answers else route
    assert take(cases, graph, model) == "escalated" and llm.calls == len(answers)
    assert cases.get("1:2")["reason"] == LINKED and cases.jobs()[0]["reason"] == "escalated"
    assert all("linked" not in user for _, user, _ in llm.prompts)  # the agents are not told


def alike(*incidents):
    """Evidence of incidents that began one after the other and have everything in common."""
    return [_row(i, i, i, i) | {"AccountUpn": "A", "DeviceId": "D"} for i in incidents]


def test_closed_cases_come_back_when_the_incident_they_are_most_like_turns_out_to_be_an_attack(env, evidence):
    graph, cases, llm = env([])
    evidence(alike(1, 2, 3, 4))
    model = info_for({"1:1", "1:2", "1:3", "1:4"})
    for i in "1234":
        assert take(cases, graph, model, ("1", i)) == "auto_closed"
    for attack, like in (("1:1", "1:2"), ("1:2", "1:3")):  # each answer leads to the next one, not to all of them at once
        cases.add_action(attack, "contain_account", "AccountUpn", "A", "alice")
        cases.update(attack, status="actioned")
        for _ in range(2):  # a second time changes nothing
            cases.attack_found(attack)
            assert take(cases, graph, model, attack.split(":")) == "actioned"
            [back] = cases.list_cases("escalated")
            assert (back["case_id"], back["reason"]) == (like, SIMILAR)
        [*_, said] = cases.audit_log(like)
        assert json.loads(said["detail_json"]) == {"reason": SIMILAR, "attack": attack, "shared": 2, "case": True}
    cases.record_grades({"1:3": BP.grade}, "carol", "analyst", "correction")
    assert cases.get("1:3")["status"] == "closed_by_person" and cases.get("1:4")["status"] == "auto_closed"
    assert llm.calls == 0 and not cases.jobs("queued")


@pytest.mark.parametrize("answers", [[], [FINISH, BP]])
def test_an_incident_most_like_a_found_attack_does_not_close_by_itself(env, evidence, answers):
    graph, cases, llm = env(answers)
    evidence(alike(1, 2))
    cases.add_label("1:1", TP.grade, "carol", "analyst", "correction")
    fast = info_for({"1:2"})
    model = (lambda key, features=False: fast(key, features) | {"route": "crew"}) if answers else fast
    assert take(cases, graph, model) == "escalated" and llm.calls == len(answers)
    assert cases.get("1:2")["reason"] == SIMILAR and cases.jobs()[0]["reason"] == "escalated"


LIKE = {"attack": "1:77", "shared": 3}  # the most similar earlier incident was a real attack


def like_an_attack(model):
    return lambda key, features=False: model(key, features) | ({"similar_attack": LIKE} if features else {})


@pytest.mark.parametrize("fast", [{"1:2"}, set()])
def test_a_case_like_an_earlier_attack_waits_for_a_person_whatever_the_model_and_the_agents_say(env, fast):
    graph, cases, llm = env([FINISH, BP])
    route = info_for(fast)
    model = like_an_attack(lambda key, features=False: route(key, features) | {"pred": BP.grade})
    cases.enqueue(("1", "2"), "replay")
    assert process(cases.claim_job("w"), cases, model, graph, random.Random(0), spot_rate=1) == "escalated"
    assert llm.calls == 2  # the person gets to read what the agents found, also where the model alone would have closed it
    assert cases.get("1:2")["reason"] == SIMILAR and case_summary(cases, "1:2")["verdict"]["grade"] == BP.grade
    log = {e["event"]: json.loads(e["detail_json"]) for e in cases.audit_log("1:2")}
    assert log["routed_to_crew"]["similar_attack"] == LIKE and log["escalated"] == {"reason": SIMILAR} | LIKE
    assert cases.spot_checks() == []  # a person looks at it anyway
    assert all("1:77" not in user for _, user, _ in llm.prompts)  # the agents are not told
    cases.record_grades({"1:2": BP.grade}, "carol", "analyst", "correction")
    assert cases.run_again("1:2") and take(cases, graph, model) == "closed_by_person" and llm.calls == 2


def unsure(model, chance=ASK_FROM):
    return lambda key, features=False: model(key, features) | {"pred": BP.grade, "p_TP": chance}


@pytest.mark.parametrize("fast", [{"1:2"}, set()])
@pytest.mark.parametrize("chance, status, reason, calls", [
    (ASK_FROM, "escalated", UNSURE, 2), (ASK_FROM - .001, "closed_no_action", None, 2)])
def test_a_person_is_asked_when_the_model_sees_no_attack_but_gives_it_a_real_chance(env, fast, chance, status, reason, calls):
    graph, cases, llm = env([FINISH, BP])
    model = unsure(info_for(fast), chance)
    if fast and not reason:  # a sure one closes at once
        status, reason, calls = "auto_closed", f"model:{BP.grade}", 0
    cases.enqueue(("1", "2"), "replay")
    assert process(cases.claim_job("w"), cases, model, graph, random.Random(0), spot_rate=1) == status
    assert cases.get("1:2")["reason"] == reason and llm.calls == calls
    assert case_summary(cases, "1:2")["verdict"]["grade"] == BP.grade  # the model's grade stands until a person gives one
    assert bool(cases.spot_checks()) == (status != "escalated")  # a person looks at it anyway
    cases.record_grades({"1:2": BP.grade}, "carol", "analyst", "correction")
    assert cases.get("1:2")["status"] == ("closed_by_person" if status == "escalated" else status)
    assert cases.run_again("1:2") and take(cases, graph, model) == cases.get("1:2")["status"] and llm.calls == calls


@pytest.mark.parametrize("asks, reason", [(like_an_attack(says(BP.grade)), SIMILAR), (unsure(says(BP.grade)), UNSURE)])
def test_a_closed_case_waits_for_a_person_once_the_own_grades_speak_for_an_attack(env, asks, reason):
    graph, cases, llm = env([FINISH, BP9])
    assert work(cases, graph, says(BP.grade, own_grades=0)) == "closed_no_action"
    assert work(cases, graph, asks, OWN_GRADES) == "escalated" and llm.calls == 2
    assert cases.get(f"{NEW}:9")["reason"] == reason
    assert work(cases, graph, says(BP.grade), NEW_ALERTS) == "escalated"  # harmless noise does not take it away again


def test_the_agents_need_not_look_at_what_came_with_a_persons_grade(env):
    graph, cases, llm = env([])
    model = info_for({"1:2", "1:3"}, linked=["1:2", "1:3"])
    assert take(cases, graph, model) == "auto_closed"
    for i, grade in (("3", TP.grade), ("4", BP.grade)):
        cases.record_grades({f"1:{i}": grade}, "alice", "uploader", "upload")
        assert take(cases, graph, model, ("1", i)) == "closed_by_person" and cases.get("1:2")["reason"] == LINKED
        assert (cases.get(f"1:{i}")["reason"], cases.gradings()[f"1:{i}"]["p_TP"]) == (GRADED, 0.01 if i == "3" else 0.99)
        assert cases.run_again(f"1:{i}", NEW_ALERTS) and take(cases, graph, model, ("1", i)) == "closed_by_person"
    assert llm.calls == 0 and not cases.jobs("queued")


def test_an_attack_from_a_file_that_is_graded_again_here_gets_an_action_to_approve(env):
    graph, cases, _ = env([FINISH, TP9, CONTAIN9])
    cases.record_grades({f"{NEW}:9": TP.grade}, "alice", "uploader", "upload")
    assert work(cases, graph, says(TP.grade)) == "closed_by_person"
    cases.record_grades({f"{NEW}:9": TP.grade}, "alice", "uploader", "correction")
    assert process(cases.claim_job("w"), cases, says(TP.grade), graph, rng=random.Random(0)) == "awaiting_approval"


@pytest.mark.parametrize("reason", [FOUND, OWN_GRADES, NEW_ALERTS])
def test_an_error_while_a_decided_case_is_scored_again_leaves_the_persons_decision_alone(env, reason):
    graph, cases, _ = env([])
    cases.create("1:2", "1", "2")
    cases.update("1:2", status="closed_by_person")
    cases.add_label("1:2", TP.grade, "carol", "analyst", "correction")
    assert cases.run_again("1:2", reason)

    def broken(key, features=False):
        raise RuntimeError("scorer down")
    assert take(cases, graph, broken) == "failed" and cases.get("1:2")["status"] == "closed_by_person"


@pytest.mark.parametrize("reason", [FOUND, OWN_GRADES, NEW_ALERTS])
def test_an_error_on_a_finished_case_that_still_needs_a_look_hands_it_to_a_person(env, reason):
    graph, cases, _ = env([])
    cases.create("1:2", "1", "2", status="closed_no_action")
    if reason == FOUND:  # the agents are to look for an action
        cases.add_label("1:2", TP.grade, "carol", "analyst", "spot_check")
        cases.attack_found("1:2")
    else:  # nobody has decided it
        assert cases.run_again("1:2", reason)

    def broken(key, features=False):
        raise RuntimeError("scorer down")
    assert take(cases, graph, broken) == "failed"
    assert (cases.get("1:2")["status"], cases.get("1:2")["reason"]) == ("escalated", "worker_error")


def test_a_case_left_investigating_is_closed_when_its_reclaimed_job_takes_the_fast_path(env):
    graph, cases, _ = env([])
    cases.create("1:2", "1", "2")  # a worker died mid-investigation: investigating, no proposal
    cases.enqueue(("1", "2"), "replay")
    assert process(cases.claim_job("w"), cases, info_for({"1:2"}), graph, rng=random.Random(0)) == "auto_closed"
    assert cases.get("1:2")["status"] == "auto_closed"


def test_worker_start_requeues_jobs_whose_case_was_left_investigating(env):
    import threading

    from triagecrew.worker import run

    graph, cases, _ = env([])
    for key, case_status, finish in ((("1", "2"), "investigating", True), (("3", "4"), "awaiting_approval", True),
                                     (("5", "6"), "investigating", False)):  # 5:6 is still running under its lease
        cases.enqueue(key, "replay")
        job = cases.claim_job("w")
        if finish:
            cases.finish_job(job["job_id"], "done", "auto_closed")
        cases.create(":".join(key), *key)
        cases.update(":".join(key), status=case_status)
    stop = threading.Event()
    stop.set()  # only the start-up repair runs
    run(cases, None, graph, stop)
    assert {j["case_key"]: j["status"] for j in cases.jobs()} == {"1:2": "queued", "3:4": "done", "5:6": "running"}


def test_rolling_back_to_the_model_the_worker_kept_clears_the_load_error(env):
    from triagecrew.worker import ProductionModel

    graph, cases, _ = env([])
    cases.register_model("v1", "models/v1", {}, stage="production")
    cases.register_model("v2", "models/v2", {})

    def load(path):
        if path.name == "v2":
            raise RuntimeError("bad bundle")
        return info_for(set())
    model = ProductionModel(cases, load)
    cases.set_production("v2", "root")
    model.refresh()
    assert model.version == "v1" and "v2" in model.error
    cases.set_production("v1", "root")  # the admin rolls back to the model the worker kept
    model.refresh()
    assert model.version == "v1" and model.error is None and model.failed is None


class FakeShadow:
    """A candidate that disagrees with production: it would send every incident to the crew."""

    def __init__(self, fails=False):
        self.version, self.error, self.fails, self.calls = "v2", None, fails, 0

    def info(self, key, **kw):
        self.calls += 1
        if self.fails:
            raise RuntimeError("candidate broke")
        return {"pred": "TruePositive", "p_TP": 0.9, "route": "crew"}


def test_shadow_scoring_never_changes_routing_or_the_case(env):
    graph, cases, llm = env([])
    shadow = FakeShadow()
    cases.enqueue(("1", "2"), "replay")
    info = info_for({"1:2"})
    assert process(cases.claim_job("w"), cases, info, graph, rng=random.Random(0), shadow=shadow) == "auto_closed"
    assert cases.get("1:2")["status"] == "auto_closed" and llm.calls == 0  # production routed it; no crew
    [row] = cases.shadow_rows("v2")
    assert (row["prod_route"], row["cand_route"], row["cand_pred"]) == ("fast_path", "crew", "TruePositive")
    assert all("v2" not in e["detail_json"] and "cand" not in e["detail_json"] for e in cases.audit_log("1:2"))


def test_a_failing_shadow_model_never_touches_the_incident(env):
    graph, cases, _ = env([])
    shadow = FakeShadow(fails=True)
    cases.enqueue(("1", "2"), "replay")
    assert process(cases.claim_job("w"), cases, info_for({"1:2"}), graph, rng=random.Random(0),
                   shadow=shadow) == "auto_closed"
    assert cases.get("1:2")["status"] == "auto_closed" and cases.shadow_rows("v2") == []
    assert "candidate broke" in shadow.error
    shadow.fails = False  # the next incident scores: the status line must not keep the old failure
    cases.enqueue(("1", "3"), "replay")
    process(cases.claim_job("w"), cases, info_for({"1:3"}), graph, rng=random.Random(0), shadow=shadow)
    assert shadow.error is None and len(cases.shadow_rows("v2")) == 1


def test_shadow_model_follows_the_newest_candidate_and_never_retries_a_bad_one(env):
    from triagecrew.worker import ShadowModel

    graph, cases, _ = env([])
    cases.register_model("v1", "models/v1", {}, stage="production")
    loads = []

    def load(path):
        loads.append(path.name)
        if path.name == "v3":
            raise RuntimeError("scores differ")
        return info_for(set())
    shadow = ShadowModel(cases, load)
    assert shadow.info is None and shadow.version is None  # no candidate: nothing is shadowed
    cases.register_model("v2", "models/v2", {})
    shadow.refresh()
    shadow.refresh()
    assert shadow.version == "v2" and shadow.info is not None and loads == ["v2"]
    cases.register_model("v3", "models/v3", {})
    shadow.refresh()
    shadow.refresh()
    assert shadow.info is None and "scores differ" in shadow.error and loads == ["v2", "v3"]  # not retried
    cases.set_production("v3", "root")  # v3 promoted: v2 is the candidate again
    shadow.refresh()
    assert shadow.version == "v2" and shadow.error is None and shadow.info is not None


def test_worker_start_drops_old_scored_rows(env):
    import threading

    from triagecrew.worker import run

    graph, cases, _ = env([])
    cases.add_scored("1:2", "TruePositive", 0.9, [1.0], "v1")
    cases._x("UPDATE scored SET ts = 1")
    stop = threading.Event()
    stop.set()
    run(cases, None, graph, stop)
    assert cases.scored(since=0) == []


class Clock(threading.Event):
    """A `stop` for the real run() whose wait() moves the clock of the worker and the store instead of sleeping, so
    days pass in a moment. `events`: {second: function}, called when the clock gets there. `looks`: the seconds at
    which the worker used the database since its last wait."""

    def __init__(self, monkeypatch, until, events=None):
        super().__init__()
        self.s, self.until, self.events, self.looks, self.longest = 0.0, until, sorted((events or {}).items()), [], 0
        self.uses = ACTIVITY.uses
        fake = SimpleNamespace(time=lambda: 1.8e9 + self.s, monotonic=lambda: 1000 + self.s, strftime=time.strftime)
        monkeypatch.setattr("triagecrew.worker.time", fake)
        monkeypatch.setattr("triagecrew.crew.store.time", fake)

    def wait(self, timeout=None):
        if ACTIVITY.uses != self.uses:
            self.looks.append(round(self.s))
        self.s, self.longest = self.s + timeout, max(self.longest, timeout)
        while self.events and self.events[0][0] <= self.s:
            self.events.pop(0)[1]()
        self.uses = ACTIVITY.uses
        if self.s >= self.until:
            self.set()
        return self.is_set()


@pytest.fixture
def idle(env, db, monkeypatch):
    """idle(until, events, script) runs the real run() from second 0 with production v1 and candidate v2, every
    incident on the fast path unless a crew `script` is given. `other` is a second store of the same process."""
    monkeypatch.delenv("WORKER_IDLE_MAX_S", raising=False)
    graph, cases, llm = env([])
    cases.register_model("v1", "models/v1", {}, stage="production")
    cases.register_model("v2", "models/v2", {})
    other = CaseStore(db[0])

    def go(until, events=None, script=None, during=None):
        clock = Clock(monkeypatch, until, events)
        llm.script = list(script or [])
        seen = SimpleNamespace(clock=clock, scored=[], loaded=[], status={"stage": "running", "error": None})
        go.seen = seen

        def load(path):
            seen.loaded.append((path.name, clock.s))

            def info(key, features=False):
                if features and during:
                    during(clock)
                if features:
                    seen.scored.append((":".join(key), path.name, clock.s))
                return info_for(set() if script else {":".join(key)})(key, features)
            return info
        model, shadow = ProductionModel(cases, load), ShadowModel(cases, load)
        uses = ACTIVITY.uses
        run(cases, model, graph, clock, seed=1, shadow=shadow, status=seen.status)
        seen.uses = ACTIVITY.uses - uses
        return seen
    return SimpleNamespace(go=go, cases=cases, other=other, graph=graph, llm=llm, db=db[0])


def elsewhere(fn, *args):
    """A write by another process: the same database, but none of this process's counters."""
    def event():
        before = ACTIVITY.uses, ACTIVITY.writes
        fn(*args)
        ACTIVITY.uses, ACTIVITY.writes = before
    return event


def test_an_idle_worker_backs_off_to_half_an_hour(idle):
    seen = idle.go(86_400)
    assert seen.clock.looks[:8] == [0, 2, 10, 42, 170, 682, 2482, 4282]  # waits 2, 8, 32, 128, 512, then 1800
    assert {b - a for a, b in zip(seen.clock.looks[5:], seen.clock.looks[6:])} == {1800}
    assert seen.uses < 60  # statements in a day, the start-up repair included (was 43,200 looks)


def test_a_write_by_this_process_ends_the_wait_and_the_delay_starts_again(idle):
    seen = idle.go(5200, {5000: lambda: idle.other.enqueue(("1", "2"), "api")})
    [(case, _, at)] = seen.scored
    assert case == "1:2" and 5000 <= at <= 5001
    assert idle.cases.jobs()[0]["status"] == "done"
    after = [t - at for t in seen.clock.looks if t >= at]
    assert after == [0, 2, 10, 42, 170]


def test_a_job_queued_while_the_worker_looks_is_not_missed(idle, monkeypatch):
    real, late = idle.cases.next_due, []

    def next_due(*a):  # at the look at second 682 the job lands just after the database answered "nothing"
        due = real(*a)
        if not late and seen_at() == 682:
            late.append(idle.other.enqueue(("1", "2"), "api"))
        return due
    monkeypatch.setattr(idle.cases, "next_due", next_due)

    def seen_at():
        import triagecrew.worker as w
        return round(w.time.monotonic() - 1000)
    seen = idle.go(3000)
    assert late and [case for case, _, _ in seen.scored] == ["1:2"]
    assert 682 <= seen.scored[0][2] <= 683


def test_a_deferred_job_is_picked_up_when_it_is_due(idle):
    seen = idle.go(5000, {3000: lambda: idle.other.enqueue(("1", "2"), "api")},
                   script=[LLMUnavailable("quota"), FINISH, TP, CONTAIN])
    first, second = [at for _, _, at in seen.scored]
    assert 600 <= second - first <= 601  # process() defers by 600 s; the waits alone would give 682
    assert idle.cases.get("1:2")["status"] == "awaiting_approval"


def test_a_dead_workers_job_is_picked_up_when_its_lease_ends(idle):
    def claimed_elsewhere():
        idle.other.enqueue(("1", "2"), "api")
        assert idle.other.claim_job("w-dead")
    seen = idle.go(9000, {3000: elsewhere(claimed_elsewhere)})
    [(_, _, at)] = seen.scored
    assert 4800 <= at <= 4802


def test_a_promotion_and_a_rollback_are_loaded_within_30_s_from_deep_idle(idle):
    seen = idle.go(9000, {4990: lambda: idle.other.enqueue(("1", "1"), "api"),  # the registry was read just before
                          5000: lambda: idle.other.set_production("v2", "root"),
                          8000: lambda: idle.other.set_production("v1", "root", replaced="rolled_back")})
    at = {name: s for name, s in seen.loaded}  # the last load of each (v2 was also loaded at 0, as the candidate)
    assert 5000 <= at["v2"] <= 5030 and 8000 <= at["v1"] <= 8030


def test_a_promotion_while_a_job_is_scored_is_loaded_within_30_s(idle):
    def promote(clock):
        if clock.s >= 5000 and idle.other.production()["version"] == "v1":
            idle.other.set_production("v2", "root")
    seen = idle.go(9000, {4990: lambda: idle.other.enqueue(("1", "1"), "api"),
                          5000: lambda: idle.other.enqueue(("1", "2"), "api")}, during=promote)
    assert [c for c, _, _ in seen.scored] == ["1:1", "1:2"]
    assert idle.cases.production()["version"] == "v2"
    assert [s for name, s in seen.loaded if name == "v2" and 5000 <= s <= 5030]


def test_stop_ends_a_long_wait(idle):
    seen = idle.go(5000)  # stops in the middle of the wait from 4282 to 6082
    assert seen.clock.s == 5000 and seen.clock.longest <= 1  # it looks at `stop` once a second


def test_idle_max_2_polls_every_2_s_and_reads_the_registry_every_30_s(idle, monkeypatch):
    monkeypatch.setenv("WORKER_IDLE_MAX_S", "2")
    seen = idle.go(400, {201: elsewhere(idle.other.enqueue, ("1", "2"), "replay"),
                         301: elsewhere(idle.other.set_production, "v2", "root")})
    assert seen.clock.looks == list(range(0, 400, 2))
    assert 201 <= seen.scored[0][2] <= 203
    assert [s for name, s in seen.loaded if name == "v2" and 301 <= s <= 333]


def test_another_process_s_job_waits_at_most_half_an_hour_and_gets_the_promoted_model(idle):
    seen = idle.go(9000, {3000: elsewhere(idle.other.set_production, "v2", "root"),
                          3001: elsewhere(idle.other.enqueue, ("1", "2"), "replay")})
    [(case, model, at)] = seen.scored
    assert (case, model) == ("1:2", "v2") and 3001 < at <= 3001 + 1800


DOWN = sqlite3.OperationalError("disk I/O error")


def fails(monkeypatch, obj, name, when=lambda *a: True, times=1, error=DOWN):
    """obj.name raises `error` the first `times` times that `when(*args)` holds; returns the list of failures."""
    real, failed = getattr(obj, name), []

    def call(*a, **kw):
        if len(failed) < times and when(*a):
            failed.append(a)
            raise error
        return real(*a, **kw)
    monkeypatch.setattr(obj, name, call)
    return failed


def test_a_failing_registry_read_does_not_strand_a_job(idle, monkeypatch):
    def broken():
        if idle.cases.jobs():
            raise RuntimeError("not a database error")
        return real()
    real = idle.cases.production
    monkeypatch.setattr(idle.cases, "production", broken)
    with pytest.raises(RuntimeError, match="not a database error"):
        idle.go(9000, {5000: lambda: idle.other.enqueue(("1", "2"), "api")})
    assert [j["status"] for j in idle.cases.jobs()] == ["queued"]  # not "running" until its lease ends


def test_a_promotion_whose_registry_read_failed_is_still_loaded(idle, monkeypatch):
    failed = fails(monkeypatch, idle.cases, "production", lambda: idle.go.seen.clock.s >= 5000)
    seen = idle.go(9000, {5000: lambda: idle.other.set_production("v2", "root")})
    assert failed and [s for name, s in seen.loaded if name == "v2" and 5000 <= s <= 5030]


def test_the_worker_outlives_a_database_outage(idle, monkeypatch):
    stages = []
    down = fails(monkeypatch, idle.cases, "_run", lambda *a: 5000 <= idle.go.seen.clock.s < 5300, times=999)

    def note():
        stages.append(dict(idle.go.seen.status))
    seen = idle.go(9000, {4999: note, 5000: lambda: idle.other.enqueue(("1", "1"), "api"), 5050: note,
                          5100: lambda: idle.other.enqueue(("1", "2"), "api"), 8999: note})
    assert len(down) < 10
    assert [(s["stage"], s["error"]) for s in stages] == [
        ("running", None), ("database error", "OperationalError (details in the log)"), ("running", None)]
    assert [c for c, _, _ in seen.scored] == ["1:1", "1:2"]
    assert all(5300 <= at <= 5300 + 600 for _, _, at in seen.scored)
    assert {j["status"] for j in idle.cases.jobs()} == {"done"}


def test_retries_grow_to_ten_minutes_and_a_write_or_stop_ends_the_wait(idle, monkeypatch):
    tries = []
    fails(monkeypatch, idle.cases, "_run", times=999, when=lambda *a: idle.go.seen.clock.s >= 5000
          and (tries.append(round(idle.go.seen.clock.s)) or True))
    seen = idle.go(8500, {5000: lambda: idle.other.enqueue(("1", "1"), "api"),
                          8000: lambda: idle.other.enqueue(("1", "2"), "api")})
    assert [b - a for a, b in zip(tries, tries[1:])][:7] == [5, 20, 80, 320, 600, 600, 600]
    assert 8000 in tries and seen.clock.s == 8500  # the write ended one wait, stop the last


def test_a_second_outage_starts_again_with_a_short_wait(idle, monkeypatch):
    tries = []
    fails(monkeypatch, idle.cases, "_run", times=999, when=lambda *a: (
        5000 <= idle.go.seen.clock.s < 5300 or 7000 <= idle.go.seen.clock.s < 7020)
        and (tries.append(round(idle.go.seen.clock.s)) or True))
    idle.go(7100, {5000: lambda: idle.other.enqueue(("1", "1"), "api"),
                   7000: lambda: idle.other.enqueue(("1", "2"), "api")})
    assert tries == [5000, 5005, 5025, 5105, 7000, 7005]
    assert {j["status"] for j in idle.cases.jobs()} == {"done"}


def test_the_start_up_repair_is_retried(idle, monkeypatch):
    failed = [fails(monkeypatch, idle.cases, name) for name in ("requeue_stuck", "prune")]
    idle.cases.enqueue(("1", "2"), "api")
    seen = idle.go(100)
    assert all(failed) and [c for c, _, _ in seen.scored] == ["1:2"]


@pytest.mark.parametrize("error", [sqlite3.ProgrammingError("bug"), psycopg.ProgrammingError("bug"), KeyError("bug")])
def test_a_programming_error_still_ends_the_worker(idle, monkeypatch, error):
    fails(monkeypatch, idle.cases, "next_due", lambda: idle.go.seen.clock.s >= 100, error=error)
    with pytest.raises(type(error)):
        idle.go(9000)


@pytest.mark.parametrize("error", [DOWN, psycopg.OperationalError("gone"), psycopg_pool.PoolTimeout("30 s")])
def test_a_database_error_after_an_auto_close_keeps_the_case_closed(idle, monkeypatch, error):
    failed = fails(monkeypatch, idle.cases, "finish_job", error=error)
    seen = idle.go(5100, {5000: lambda: idle.other.enqueue(("1", "2"), "api")})
    assert failed and idle.cases.get("1:2")["status"] == "auto_closed"
    [job] = idle.cases.jobs()
    assert (job["status"], job["reason"], job["attempts"]) == ("done", "auto_closed", 2)
    assert seen.scored[-1][2] <= 5010  # put back by the worker itself, not after its 30 min lease


def test_a_database_error_after_the_crew_keeps_the_case_awaiting_approval(idle, monkeypatch):
    failed = fails(monkeypatch, idle.cases, "finish_job")
    idle.go(5100, {5000: lambda: idle.other.enqueue(("1", "2"), "api")}, script=[FINISH, TP, CONTAIN])
    assert failed and idle.llm.calls == 3  # not investigated twice
    assert idle.cases.jobs()[0]["status"] == "done"
    assert idle.cases.get("1:2")["status"] == "awaiting_approval"
    assert decide(idle.graph, idle.cases, "1:2", "alice", approve=True) == "actioned"


@pytest.mark.parametrize("where", ["audit", "checkpoint"])
def test_a_case_cut_off_before_its_approval_was_saved_is_investigated_again(idle, monkeypatch, where):
    """The case says awaiting_approval, but the crew's saved state is older: an approval could not be acted on."""
    if where == "audit":
        failed = fails(monkeypatch, idle.cases, "audit", lambda case, event: event == "awaiting_approval")
    else:  # the save after output_guard; an earlier one that fails can stop the crew before the case awaits anything
        failed = fails(monkeypatch, idle.graph.checkpointer, "put", lambda config, checkpoint, *a:
                       checkpoint["channel_values"].get("status") == "awaiting_approval")
    idle.go(5100, {5000: lambda: idle.other.enqueue(("1", "2"), "api")}, script=[FINISH, TP, CONTAIN] * 2)
    assert failed and idle.llm.calls == 6
    assert idle.cases.get("1:2")["status"] == "awaiting_approval"
    assert decide(idle.graph, idle.cases, "1:2", "alice", approve=True) == "actioned"


def test_a_database_error_in_the_shadow_write_is_not_a_shadow_error(env, monkeypatch):
    graph, cases, _ = env([])
    fails(monkeypatch, cases, "add_shadow")
    cases.enqueue(("1", "2"), "replay")
    shadow = FakeShadow()
    with pytest.raises(sqlite3.OperationalError):
        process(cases.claim_job("w"), cases, info_for({"1:2"}), graph, rng=random.Random(0), shadow=shadow)
    assert shadow.error is None


@pytest.mark.parametrize("error", [httpx.ConnectError("refused"), ConnectionResetError("reset"),
                                   openai.APIConnectionError(request=httpx.Request("POST", "http://llm"))])
def test_a_network_error_is_not_taken_for_a_database_error(env, error):
    graph, cases, _ = env([])
    cases.enqueue(("3", "4"), "replay")

    def broken(key, features=False):
        raise error
    assert process(cases.claim_job("w"), cases, broken, graph, rng=random.Random(0)) == "failed"
    assert cases.get("3:4")["reason"] == "worker_error"


def test_a_database_error_in_a_registry_audit_leaves_the_models_state_right(env, monkeypatch):
    graph, cases, _ = env([])
    cases.register_model("v1", "models/v1", {}, stage="production")
    tries = []

    def load(path):
        tries.append(path.name)
        if path.name == "v2":
            raise RuntimeError("bad bundle")
        return info_for(set())
    model = ProductionModel(cases, load)
    cases.register_model("v2", "models/v2", {})
    cases.set_production("v2", "root")
    fails(monkeypatch, cases, "audit")
    with pytest.raises(sqlite3.OperationalError):
        model.refresh()
    model.refresh()
    assert tries == ["v1", "v2"] and "bad bundle" in model.error and model.version == "v1"  # not loaded again

    cases.register_model("v3", "models/v3", {})
    shadow = ShadowModel(cases, lambda path: None)
    cases.register_model("v4", "models/v4", {})
    shadow.load = load
    fails(monkeypatch, cases, "audit")
    with pytest.raises(sqlite3.OperationalError):
        shadow.refresh()
    assert shadow.version == "v4" and shadow.info is not None and shadow.error is None  # it did load


def test_the_status_shows_a_switch_whose_audit_failed(idle, monkeypatch):
    fails(monkeypatch, idle.cases, "audit", lambda case, event: case == "model:v2" and event == "model_loaded")
    shown = []
    idle.go(5100, {5000: lambda: idle.other.set_production("v2", "root"),
                   5003: lambda: shown.append(idle.go.seen.status["model"])})
    assert shown == ["v2"]


def test_the_worker_start_releases_a_case_left_deciding_by_a_dead_process(idle, monkeypatch):
    for case, age in (("1:2", 301), ("3:4", 10)):  # 3:4 may be a decision in another process right now
        idle.cases.create(case, *case.split(":"))
        idle.cases.update(case, status="deciding")
        idle.cases._x("UPDATE cases SET updated_at = ? WHERE case_id = ?", (1.8e9 - age, case))
    idle.go(1)
    assert idle.cases.get("1:2")["status"] == "awaiting_approval" and idle.cases.get("3:4")["status"] == "deciding"


def test_a_rejection_during_an_outage_wakes_the_worker_and_is_on_record(idle, monkeypatch):
    fails(monkeypatch, idle.cases, "audit", lambda case, event: event == "awaiting_approval")
    told = []

    def reject():
        try:
            decide(idle.graph, idle.cases, "1:2", "alice", approve=False)
        except NotCounted as e:
            told.append(str(e))
    seen = idle.go(5100, {5000: lambda: idle.other.enqueue(("1", "2"), "api"), 5003: reject},
                   script=[FINISH, TP, CONTAIN] * 2)
    assert "not recorded" in told[0] and seen.scored[-1][2] <= 5004  # at once, not at the next try (5005)
    assert "decision_not_counted" in [e["event"] for e in idle.cases.audit_log("1:2")]
    assert idle.cases.get("1:2")["status"] == "awaiting_approval" and idle.cases.actions("1:2") == []
    assert decide(idle.graph, idle.cases, "1:2", "bob", approve=True) == "actioned"


@pytest.mark.parametrize("job", [None, "queued"])
def test_a_running_worker_frees_a_case_left_deciding_and_goes_idle_again(idle, job):
    """A quick restart in the middle of a decision: the case is too young to be freed at the worker's start."""
    idle.llm.script = [FINISH, TP, CONTAIN]
    assert run_case(idle.graph, idle.cases, ("1", "2")) == "awaiting_approval"
    if job:
        idle.cases.enqueue(("1", "2"), "api")
    idle.cases.update("1:2", status="deciding")
    idle.cases._x("UPDATE cases SET updated_at = ?", (1.8e9 - 10,))
    freed = []
    seen = idle.go(86_400, {289: lambda: freed.append(idle.cases.get("1:2")["status"]),
                            292: lambda: freed.append(idle.cases.get("1:2")["status"])}, script=[FINISH, TP, CONTAIN])
    assert freed == ["deciding", "awaiting_approval"]
    assert all(j["status"] == "done" for j in idle.cases.jobs())
    after = [t for t in seen.clock.looks if t > 3000]
    assert {b - a for a, b in zip(after, after[1:])} == {1800}  # no 30 s loop: the database can sleep
    assert decide(idle.graph, idle.cases, "1:2", "alice", approve=True) == "actioned"
