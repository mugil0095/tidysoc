import json
import random

import pytest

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
