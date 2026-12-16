import random

from tests.test_crew_graph import CONTAIN, FINISH, TP
from triagecrew.llm.client import LLMUnavailable
from triagecrew.worker import process


def info_for(fast_keys):
    def info(key, features=False):
        fast = f"{key[0]}:{key[1]}" in fast_keys
        return {"pred": "BenignPositive" if fast else "TruePositive", "p_TP": 0.01 if fast else 0.9,
                "route": "fast_path" if fast else "crew"} | ({"features": [1.0, 2.0]} if features else {})
    return info


def test_fast_path_never_calls_the_llm_and_samples_spot_checks(env):
    graph, cases, llm = env([])
    rng = random.Random(0)
    keys = {f"1:{i}" for i in range(1000)}
    for k in sorted(keys):
        cases.enqueue(tuple(k.split(":")), "replay")
    while (job := cases.claim_job("w")):
        assert process(job, cases, info_for(keys), graph, rng=rng) == "auto_closed"
    assert llm.calls == 0
    assert len(cases.list_cases("auto_closed")) == 1000 and not cases.jobs("queued")
    r = random.Random(0)
    assert len(cases.spot_checks()) == sum(r.random() < 0.02 for _ in range(1000))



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
