import re
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from triagecrew.api.app import create_app
from triagecrew.api.metrics import Latency
from triagecrew.crew.store import ACTIVITY, LINKED, SIMILAR, UNSURE, CaseStore
from triagecrew.drift import profile

TOKEN = {"Authorization": "Bearer scrape-secret"}


@pytest.fixture(autouse=True)
def token(monkeypatch):
    monkeypatch.setenv("METRICS_TOKEN", "scrape-secret")


def scrape(client, headers=TOKEN):
    r = client.get("/metrics", headers=headers)
    assert r.status_code == 200
    return {f.name: f for f in text_string_to_metric_families(r.text)}


def samples(families, name):
    return {tuple(sorted(s.labels.items())): s.value for s in families[name].samples}


def test_no_token_wrong_token_or_unset_token_gives_no_data(env, monkeypatch):
    graph, cases, _ = env([])
    client = TestClient(create_app(cases, graph))
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert client.get("/metrics", headers={"Authorization": "scrape-secret"}).status_code == 401
    assert "triagecrew" not in client.get("/metrics", headers={"Authorization": "Bearer nope"}).text
    monkeypatch.delenv("METRICS_TOKEN")
    for headers in ({}, TOKEN):
        r = client.get("/metrics", headers=headers)
        assert r.status_code == 404 and "triagecrew" not in r.text


def test_values_match_the_store_and_the_worker(env):
    graph, cases, _ = env([])
    for i in range(3):
        cases.enqueue(("1", str(i)), source="t")
    cases._x("UPDATE jobs SET status = 'done' WHERE case_key = ?", (cases.jobs()[0]["case_key"],))
    cases.create("1:1", "1", "1")
    cases.add_scored("1:1", "TruePositive", 0.9, [1.0], "v1")
    cases.add_scored("1:2", "TruePositive", 0.9, [1.0], "v1")
    worker = {"stage": "running", "model": "v1", "model_error": None, "shadow": "v2", "shadow_error": "boom"}
    fam = scrape(TestClient(create_app(cases, graph, worker=worker)))
    assert samples(fam, "triagecrew_jobs") == {(("status", "queued"),): 2.0, (("status", "done"),): 1.0}
    assert samples(fam, "triagecrew_cases") == {(("status", "investigating"),): 1.0}
    assert samples(fam, "triagecrew_scored") == {(("version", "v1"),): 2.0}
    assert samples(fam, "triagecrew_worker_running") == {(): 1.0}
    assert samples(fam, "triagecrew_model_info") == {(("production", "v1"), ("shadow", "v2")): 1.0}
    assert samples(fam, "triagecrew_model_load_error") == {(): 0.0}
    assert samples(fam, "triagecrew_shadow_error") == {(): 1.0}
    assert "triagecrew_drift_level" not in fam  # no production model: the drift series are left out


@pytest.mark.parametrize("stage,label", [("starting", "starting"), ("no data", "no data"), ("running", "running"),
                                         ("failed", "failed"), ("boom at 1:2", "other")])
def test_worker_stage_is_one_series_with_a_fixed_label(env, stage, label):
    graph, cases, _ = env([])
    fam = scrape(TestClient(create_app(cases, graph, worker={"stage": stage, "error": "x"})))
    assert samples(fam, "triagecrew_worker_stage") == {(("stage", label),): 1.0}


def test_no_worker_in_this_process_gives_no_stage(env):
    graph, cases, _ = env([])
    assert samples(scrape(TestClient(create_app(cases, graph))), "triagecrew_worker_stage") == {}


def test_escalated_cases_are_counted_by_a_fixed_set_of_reasons(env):
    graph, cases, _ = env([])
    rows = [("escalated", "llm_error"), ("escalated", "llm_error"), ("escalated", "input_guard:injection"),
            ("escalated", "case 1:2 of alice"), ("escalated", "another text"), ("escalated", None),
            ("auto_closed", "model:FalsePositive"), ("investigating", None)]
    for i, (status, reason) in enumerate(rows):
        cases.create(f"1:{i}", "1", str(i))
        cases.update(f"1:{i}", status=status, reason=reason)
    r = TestClient(create_app(cases, graph)).get("/metrics", headers=TOKEN)
    fam = {f.name: f for f in text_string_to_metric_families(r.text)}
    assert samples(fam, "triagecrew_cases_escalated") == {
        (("reason", "llm_error"),): 2.0, (("reason", "input_guard:injection"),): 1.0, (("reason", "other"),): 3.0}
    assert "alice" not in r.text


def test_every_stage_and_reason_the_code_writes_has_its_own_label():
    from triagecrew.api.metrics import ESCALATIONS, STAGES

    src = Path(__file__).resolve().parent.parent / "src" / "triagecrew"
    stage = r'\bstage(?:"\]|"|) ?[=:] ?"([^"]+)"'
    serve, graph, worker, guard = ((src / p).read_text(encoding="utf-8") for p in (
        "serve.py", "crew/graph.py", "worker.py", "guardrails/input.py"))
    assert set(re.findall(stage, serve + worker)) == set(STAGES) and "database error" in STAGES
    reasons = set(re.findall(r'escalate\(s, "(\w+)"', graph)) | set(re.findall(r'"escalated", reason="(\w+)"', worker))
    reasons |= {f"input_guard:{r}" for r in re.findall(r'reason="(\w+)"', guard)} | {LINKED, SIMILAR, UNSURE}
    assert reasons == set(ESCALATIONS)


def test_series_count_does_not_grow_with_the_number_of_cases(env):
    def n_series(n):
        graph, cases, _ = env([])
        for i in range(n):
            cases.create(f"1:{i}", "1", str(i))
            cases.add_scored(f"1:{i}", "TruePositive", 0.9, [1.0], "v1")
            cases.enqueue(("1", str(i)), source="t")
        text = TestClient(create_app(cases, graph)).get("/metrics", headers=TOKEN).text
        return sum(len(f.samples) for f in text_string_to_metric_families(text)), text
    small, big = n_series(10), n_series(1000)
    assert small[0] == big[0]
    assert "1:999" not in big[1]


def test_request_durations_are_a_histogram(env):
    graph, cases, _ = env([])
    client = TestClient(create_app(cases, graph))
    client.get("/healthz")
    client.get("/healthz")
    fam = scrape(client)["triagecrew_http_request_duration_seconds"]
    by = {s.name: s for s in fam.samples if not s.labels}
    assert by["triagecrew_http_request_duration_seconds_count"].value >= 2
    buckets = {s.labels["le"]: s.value for s in fam.samples if s.name.endswith("_bucket")}
    assert list(buckets) == ["0.01", "0.05", "0.1", "0.25", "0.5", "1", "2.5", "5", "10", "+Inf"]
    assert list(buckets.values()) == sorted(buckets.values())


def test_latency_puts_each_observation_in_the_right_bucket():
    lat = Latency()
    for s in (0.005, 0.01, 0.3, 99):
        lat.observe(s)
    got = {line.split()[0]: int(line.split()[1]) for line in lat.lines("x") if "_bucket" in line}
    assert got['x_bucket{le="0.01"}'] == 2 and got['x_bucket{le="0.5"}'] == 3 and got['x_bucket{le="+Inf"}'] == 4


def test_a_scrape_reads_the_database_only_after_something_else_used_it(env, db):
    graph, cases, _ = env([])
    other = CaseStore(db[0])  # the worker's or the replay's store in the same process
    worker = {"stage": "running", "model": "v1"}
    client = TestClient(create_app(cases, graph, worker=worker))
    other.enqueue(("1", "1"), source="t")
    assert samples(scrape(client), "triagecrew_jobs") == {(("status", "queued"),): 1.0}
    uses = ACTIVITY.uses
    worker.update(stage="failed", model="v2")
    again = scrape(client)
    assert ACTIVITY.uses == uses  # not one statement: the database can sleep
    assert samples(again, "triagecrew_jobs") == {(("status", "queued"),): 1.0}
    assert samples(again, "triagecrew_worker_running") == {(): 0.0}  # what the process knows is live
    assert samples(again, "triagecrew_model_info") == {(("production", "v2"), ("shadow", "")): 1.0}
    count = "triagecrew_http_request_duration_seconds"
    assert [s.value for s in again[count].samples if s.name == f"{count}_count"] == [1.0]  # the first scrape
    other.enqueue(("1", "2"), source="t")
    assert samples(scrape(client), "triagecrew_jobs") == {(("status", "queued"),): 2.0}


def test_a_write_during_a_scrape_shows_in_the_next_one(env, db, monkeypatch):
    graph, cases, _ = env([])
    other, real, late = CaseStore(db[0]), cases.escalations, []

    def escalations():  # runs after the jobs were counted
        if not late:
            late.append(other.enqueue(("1", "1"), source="t"))
        return real()
    monkeypatch.setattr(cases, "escalations", escalations)
    client = TestClient(create_app(cases, graph))
    assert samples(scrape(client), "triagecrew_jobs") == {}
    assert samples(scrape(client), "triagecrew_jobs") == {(("status", "queued"),): 1.0}


def test_drift_is_computed_at_most_once_an_hour_and_only_when_the_database_is_in_use(env):
    graph, cases, _ = env([])
    rng = np.random.default_rng(0)
    ref = profile(rng.poisson(3, (5000, 1)).astype(float), rng.choice(["TruePositive", "FalsePositive"], 5000),
                  ["n_alerts"])
    for i in range(600):
        cases.add_scored(f"1:{i}", "TruePositive", 0.9, [float(rng.poisson(3))], "v1")
    cases.register_model("v1", "models/phase1", {}, stage="production")
    calls, now = [], [1000.0]
    client = TestClient(create_app(cases, graph, drift_reference=lambda m: calls.append(m) or ref,
                                   clock=lambda: now[0]))
    first = scrape(client)
    assert samples(first, "triagecrew_drift_level") == {(): 2.0}  # all TruePositive vs half: the mix drifted
    assert samples(first, "triagecrew_drift_worst_psi")[()] > 0.25
    assert samples(first, "triagecrew_retrain_recommended") == {(): 1.0}
    cases.add_scored("1:9999", "TruePositive", 0.9, [3.0], "v1")
    scored = []
    real = cases.scored
    cases.scored = lambda *a, **k: scored.append(1) or real(*a, **k)
    now[0] += 59 * 60
    assert scrape(client) and scored == []  # inside the hour: no recompute, though the store was used
    now[0] += 61
    assert scrape(client) and scored == []  # past the hour, but nothing used the database: it is left alone
    cases.get("1:1")
    assert scrape(client) and len(scored) == 1  # in use again: recomputed once
    cases.get("1:1")
    assert scrape(client) and len(scored) == 1


def test_store_counts_only_known_columns():
    cases = CaseStore(":memory:")
    with pytest.raises(ValueError):
        cases.counts("jobs", "status; DROP TABLE jobs")
    with pytest.raises(ValueError):
        cases.counts("audit", "event")


def test_no_scored_incidents_in_the_window_still_gives_parseable_metrics(env):
    graph, cases, _ = env([])
    ref = profile(np.zeros((10, 1)), ["TruePositive"] * 10, ["n_alerts"])
    cases.register_model("v1", "models/phase1", {}, stage="production")
    fam = scrape(TestClient(create_app(cases, graph, drift_reference=lambda m: ref)))
    assert samples(fam, "triagecrew_drift_level") == {(): -1.0}
    assert samples(fam, "triagecrew_drift_worst_psi") == {(): 0.0}
