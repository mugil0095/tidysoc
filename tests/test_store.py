"""Queue and spot-check storage. Runs on SQLite; also on Postgres when TEST_DATABASE_URL is set."""

import json
import time

import pytest

from triagecrew.crew.store import ACTIVITY, FOUND, GRADED, LEARN_AT, LINKED, NEW_ALERTS, SIMILAR, UNSURE, CaseStore


@pytest.fixture
def url(db):
    return db[0]


def test_a_job_is_claimed_by_one_worker_only(url):
    a, b = CaseStore(url), CaseStore(url)
    job = a.enqueue(("1", "2"), source="replay")
    first, second = a.claim_job("w1"), b.claim_job("w2")
    assert first["job_id"] == job and first["worker"] == "w1"
    assert second is None


def test_deferred_job_comes_back_after_its_delay(url):
    s = CaseStore(url)
    s.enqueue(("1", "2"), source="replay")
    job = s.claim_job("w1")
    s.defer_job(job["job_id"], "llm_quota", delay_s=3600)
    assert s.claim_job("w1") is None  # not before its time
    s.defer_job(job["job_id"], "llm_quota", delay_s=0)
    again = s.claim_job("w1")
    assert again["job_id"] == job["job_id"] and again["attempts"] == 2


def test_finished_job_is_not_claimed_and_duplicates_are_ignored(url):
    s = CaseStore(url)
    j = s.enqueue(("1", "2"), source="api")
    assert s.enqueue(("1", "2"), source="api") == j  # same incident queued once
    s.finish_job(s.claim_job("w")["job_id"], "done")
    assert s.claim_job("w") is None


def test_spot_checks_store_the_analyst_verdict(url):
    s = CaseStore(url)
    s.add_spot_check("1:2")
    assert [c["case_id"] for c in s.spot_checks()] == ["1:2"]
    s.record_spot_check("1:2", "carol", "FalsePositive")
    assert s.spot_checks() == []
    [done] = s.spot_checks(open_only=False)
    assert (done["analyst"], done["grade"]) == ("carol", "FalsePositive")


def test_one_store_is_safe_across_threads(url):
    from concurrent.futures import ThreadPoolExecutor

    s = CaseStore(url)
    for i in range(50):
        s.create(f"1:{i}", "1", str(i))

    def work(i):
        for _ in range(40):
            s.audit(f"1:{i % 50}", "read")
            s.get(f"1:{i % 50}")
            s.list_cases()
            s.claim(f"1:{i % 50}", "investigating", "investigating")
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(work, range(64)))  # re-raises any error from a thread
    assert len(s.audit_log("1:0")) == 80  # threads 0 and 50


def test_postgres_store_survives_dropped_connections(url):
    if not url.startswith("postgres"):
        pytest.skip("Postgres only (CI)")
    import psycopg

    s = CaseStore(url)
    s.create("1:1", "1", "1")
    with psycopg.connect(url, autocommit=True) as admin:  # what a server restart or Neon's idle suspend does
        admin.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                      "WHERE datname = current_database() AND pid <> pg_backend_pid()")
    assert s.get("1:1")["status"] == "investigating"


def test_a_job_left_running_by_a_dead_worker_is_claimed_again(url):
    s = CaseStore(url)
    s.enqueue(("1", "2"), source="replay")
    job = s.claim_job("w-dead")
    assert s.claim_job("w-new") is None  # still within its lease
    s._x("UPDATE jobs SET updated_at = 0 WHERE job_id = ?", (job["job_id"],))  # lease long expired
    again = s.claim_job("w-new")
    assert again["job_id"] == job["job_id"] and again["worker"] == "w-new" and again["attempts"] == 2


def test_each_uploader_gets_one_org_and_uploads_are_kept(url):
    s = CaseStore(url)
    a, b = s.tenant_org("alice"), s.tenant_org("bob")
    assert a != b and a >= 1_000_000 and s.tenant_org("alice") == a
    assert s.org_owners() == {a: "alice", b: "bob"}
    up = s.add_upload(a, "alice", b"PAR1data")
    assert [(u["upload_id"], u["org_id"], u["data"]) for u in s.uploads()] == [(up, a, b"PAR1data")]


def test_the_latest_label_per_case_wins(url):
    s = CaseStore(url)
    s.add_label("1:2", "TruePositive", "carol", "analyst", "correction")
    s.add_label("3:4", "FalsePositive", "dan", "analyst", "spot_check")
    s.add_label("1:2", "BenignPositive", "erin", "approver", "correction")  # a wrong label corrected again
    assert [r["grade"] for r in s.labels("1:2")] == ["TruePositive", "BenignPositive"]
    assert {r["case_id"]: (r["grade"], r["analyst"]) for r in s.latest_labels()} == {
        "1:2": ("BenignPositive", "erin"), "3:4": ("FalsePositive", "dan")}


def test_an_organisations_own_grades_are_the_latest_per_incident_and_nobody_elses(url):
    s = CaseStore(url)
    for case, grade in (("1000000:1", "TruePositive"), ("1000000:2", "FalsePositive"), ("1000000:1", "BenignPositive"),
                        ("1000001:1", "TruePositive"), ("1:1000000", "TruePositive")):
        s.add_label(case, grade, "alice", "uploader", "correction")
    assert s.own_grades(1_000_000) == {"1000000:1": "BenignPositive", "1000000:2": "FalsePositive"}
    assert s.own_grades(1_000_002) == {}


def test_other_cases_go_back_in_the_queue_once_at_each_step(url):
    s = CaseStore(url)
    org, other, (first, second) = s.tenant_org("alice"), s.tenant_org("bob"), LEARN_AT

    def case(org, i, status, job="done"):
        s.enqueue((str(org), str(i)), "upload")
        s.create(f"{org}:{i}", str(org), str(i))
        s.update(f"{org}:{i}", status=status)
        s._x("UPDATE jobs SET status = ? WHERE case_key = ?", (job, f"{org}:{i}"))
    for i, status in enumerate(("auto_closed", "closed_no_action", "awaiting_approval", "escalated"), 101):
        case(org, i, status)
    for i, status in enumerate(("actioned", "rejected", "deciding", "investigating"), 201):  # a person's, or running
        case(org, i, status)
    case(org, 301, "closed_no_action", job="running")
    case(other, 401, "closed_no_action")
    case(other, 402, "closed_by_person")
    s.add_label(f"{other}:402", "FalsePositive", "bob", "uploader", "correction")
    for i in range(1, second + 1):
        case(org, i, "closed_no_action")

    def grade(i):
        s.add_label(f"{org}:{i}", "FalsePositive", "alice", "uploader", "correction")
        n = s.grade_again(org)
        back = sorted(j["case_key"] for j in s.jobs("queued"))
        s._x("UPDATE jobs SET status = 'done' WHERE status = 'queued'")
        return n, back
    finished = [f"{org}:{i}" for i in (101, 102, 103, 104)]
    assert [grade(i)[0] for i in range(1, first)] == [0] * (first - 1)
    assert grade(first)[1] == sorted(finished + [f"{org}:{i}" for i in range(first + 1, second + 1)])
    assert grade(first) == grade(1) == (0, [])  # graded anew: nothing is learned twice, and no quota is burnt
    s.audit(f"upload:{org}", "graded_again", grades=first, cases=0)  # two people's fifth grade at the same moment
    assert [grade(i)[0] for i in range(first + 1, second)] == [0] * (second - first - 1)
    # at the last step the graded ones too, to compare the model with their grades; they are not counted
    assert grade(second) == (4, sorted(finished + [f"{org}:{i}" for i in range(1, second + 1)]))
    assert s.grade_again(other) == 0


def test_the_model_is_compared_with_people_where_it_knew_enough_other_grades(url):
    s = CaseStore(url)
    tp, bp, fp, enough = "TruePositive", "BenignPositive", "FalsePositive", LEARN_AT[-1] - 1
    org = s.tenant_org("alice")
    assert s.agreement(org) == {"compared": 0, "same": 0, "attacks": 0, "found": 0}

    def case(i, event, pred, own_grades=enough, org=org):
        s.audit(f"{org}:{i}", event, pred=pred, own_grades=own_grades)

    def label(i, grade, org=org):
        s.add_label(f"{org}:{i}", grade, "alice", "uploader", "correction")
    for i, event, pred, grade in ((1, "graded_before", tp, tp), (2, "routed_to_crew", bp, tp), (3, "graded_again", fp, fp),
                                  (4, "compared", bp, fp)):
        case(i, event, pred)
        label(i, grade)
    assert s.agreement(org) == {"compared": 4, "same": 2, "attacks": 2, "found": 1}
    case(4, "compared", fp)  # the latest of each counts
    label(3, tp)
    assert s.agreement(org) == {"compared": 4, "same": 2, "attacks": 3, "found": 1}
    case(5, "graded_before", bp, own_grades=enough - 1)  # it knew too little of the organisation then
    label(5, tp)
    label(6, tp)  # not looked at yet
    case(7, "graded_before", tp)  # nobody graded it
    case(8, "compared", tp, org=org + 1)  # somebody else's
    label(8, tp, org=org + 1)
    assert s.agreement(org) == {"compared": 4, "same": 2, "attacks": 3, "found": 1}


def test_new_alerts_put_cases_back_in_the_queue_and_name_those_a_person_dealt_with(url):
    s = CaseStore(url)
    states = ("done", "done", "running", "failed", "queued", "done")
    graded, approved, running, failed, waiting, other = cases = [
        f"{s.tenant_org('alice')}:{i}" for i in range(1, len(states) + 1)]
    for case, state in zip(cases, states, strict=True):
        s.enqueue(tuple(case.split(":")), "upload")
        s._x("UPDATE jobs SET status = ? WHERE case_key = ?", (state, case))
    for case in (graded, waiting):
        s.add_label(case, "FalsePositive", "alice", "uploader", "correction")
    s.add_approval(approved, "root", "approve")
    assert s.add_alerts({waiting: 1, running: 1, approved: 2, graded: 1, failed: 3}) == [graded, approved]
    assert {j["case_key"]: (j["status"], j["reason"]) for j in s.jobs()} == {
        **dict.fromkeys((graded, approved, failed), ("queued", NEW_ALERTS)),
        running: ("running", None), waiting: ("queued", None), other: ("done", None)}
    told = {case: [(e["event"], json.loads(e["detail_json"])) for e in s.audit_log(case)] for case in cases}
    assert told[approved] == [("new_alerts", {"rows": 2, "decided": True})] and told[other] == []
    assert told[waiting] == told[running] == [("new_alerts", {"rows": 1, "decided": False})]
    assert s.add_alerts({}) == []


def test_scored_incidents_are_kept_once_with_their_features(url):
    s = CaseStore(url)
    s.add_scored("1:2", "TruePositive", 0.9, [1.0, 2.5], "v1")
    s.add_scored("1:2", "FalsePositive", 0.1, [9.0, 9.0], "v1")  # a retried job is not counted twice
    s.add_scored("3:4", "BenignPositive", 0.2, [0.0, 0.6820345678901234], "v1")  # kept exactly (sits on a bin edge)
    rows = s.scored(since=0)
    assert [(r["case_id"], r["pred"], r["features"]) for r in rows] == [
        ("1:2", "TruePositive", [1.0, 2.5]), ("3:4", "BenignPositive", [0.0, 0.6820345678901234])]
    assert s.scored(since=rows[-1]["ts"] + 1) == []
    assert [r["case_id"] for r in s.scored(since=0, limit=1)] == ["3:4"]  # the most recent
    assert "features" not in s.scored(since=0, features=False)[0]


def test_registry_has_one_production_model_and_switches_in_one_step(url):
    s = CaseStore(url)
    assert s.production() is None
    assert s.register_model("v1", "models/phase1", {"test_macro_f1": 0.9}, stage="production")
    assert not s.register_model("v1", "models/other", {}, stage="candidate")  # a version is registered once
    assert s.register_model("v2", "models/v2", {"test_macro_f1": 0.91})
    prod = s.production()
    assert (prod["version"], prod["path"], prod["metrics"]) == ("v1", "models/phase1", {"test_macro_f1": 0.9})
    assert not s.set_production("v9", "root")  # unknown version: nothing changes
    assert s.production()["version"] == "v1"
    assert s.set_production("v2", "root")
    assert {m["version"]: m["stage"] for m in s.models()} == {"v1": "retired", "v2": "production"}
    assert s.production()["promoted_by"] == "root"


def test_scored_rows_say_which_model_scored_them(url):
    s = CaseStore(url)
    s.add_scored("1:2", "TruePositive", 0.9, [1.0], "v1")
    s.add_scored("3:4", "BenignPositive", 0.2, [2.0], "v2")
    assert [r["case_id"] for r in s.scored(since=0, version="v2")] == ["3:4"]
    assert [r["version"] for r in s.scored(since=0, features=False)] == ["v1", "v2"]


def test_an_older_scored_table_gains_the_version_column(url):
    old = CaseStore(url)
    old._x("DROP TABLE scored")
    old._x("CREATE TABLE scored (case_id TEXT PRIMARY KEY, ts DOUBLE PRECISION, pred TEXT, p_tp DOUBLE PRECISION, "
           "features_json TEXT)")  # as deployed before the model registry
    old._x("INSERT INTO scored VALUES ('1:2', 1.0, 'TruePositive', 0.9, '[1.0]')")
    s = CaseStore(url)
    s.add_scored("3:4", "BenignPositive", 0.2, [2.0], "v1")
    assert [(r["case_id"], r["version"]) for r in s.scored(since=0)] == [("1:2", None), ("3:4", "v1")]
    CaseStore(url)  # adding it again is a no-op


def test_the_candidate_is_the_newest_one_and_leaves_when_promoted(url):
    s = CaseStore(url)
    assert s.candidate() is None
    s.register_model("v1", "models/phase1", {}, stage="production")
    s.register_model("v2", "models/v2", {})
    s.register_model("v3", "models/v3", {})
    assert s.candidate()["version"] == "v3"
    s.set_production("v3", "root")
    assert s.candidate()["version"] == "v2"


def test_shadow_rows_keep_both_models_scores_once_per_candidate(url):
    s = CaseStore(url)
    prod = {"pred": "BenignPositive", "p_TP": 0.01, "route": "fast_path", "model_version": "v1"}
    cand = {"pred": "TruePositive", "p_TP": 0.6, "route": "crew"}
    s.add_shadow("1:2", "v2", prod, cand)
    s.add_shadow("1:2", "v2", prod | {"pred": "FalsePositive"}, cand)  # a retried job is not counted twice
    s.add_shadow("1:2", "v3", prod, cand)
    [row] = s.shadow_rows("v2")
    assert (row["prod_version"], row["prod_pred"], row["prod_route"], row["cand_pred"], row["cand_route"]) == \
        ("v1", "BenignPositive", "fast_path", "TruePositive", "crew")


def test_prune_drops_only_old_scored_and_shadow_rows(url):
    s = CaseStore(url)
    s.add_scored("1:2", "TruePositive", 0.9, [1.0], "v1")
    s.add_shadow("1:2", "v2", {"pred": "TruePositive", "p_TP": 0.9, "route": "crew"},
                 {"pred": "TruePositive", "p_TP": 0.8, "route": "crew"})
    s._x("UPDATE scored SET ts = 1")
    s._x("UPDATE shadow SET ts = 1")
    s.add_scored("3:4", "BenignPositive", 0.1, [2.0], "v1")
    assert s.prune(older_than_s=86400) == 2
    assert [r["case_id"] for r in s.scored(since=0)] == ["3:4"] and s.shadow_rows("v2") == []


def test_activity_counts_every_statement_and_only_the_writes_that_changed_something(url):
    a, b = CaseStore(url), CaseStore(url)

    def counted(fn, *args):
        uses, writes = ACTIVITY.uses, ACTIVITY.writes
        fn(*args)
        return ACTIVITY.uses - uses, ACTIVITY.writes - writes
    assert counted(a.enqueue, ("1", "2"), "api") == (2, 1)  # the insert and the read of its job id
    assert counted(b.enqueue, ("1", "2"), "replay") == (2, 0)  # already queued: nothing changed, no work for a worker
    assert counted(b.jobs) == (1, 0)
    assert counted(a.claim_job, "w") == (1, 0)  # a worker's own claim must not wake it
    assert counted(a.claim_job, "w") == (1, 0)
    assert counted(b.set_production, "v9", "root") == (1, 0)  # no such version


def test_next_due_is_when_the_next_unfinished_job_can_be_claimed(url):
    s = CaseStore(url)
    assert s.next_due() is None
    s.enqueue(("1", "1"), source="api")
    assert s.next_due() == 0  # ready now
    running = s.claim_job("w")
    assert s.next_due() == pytest.approx(running["updated_at"] + 1800, abs=1)  # a dead worker's job: after its lease
    assert s.next_due(lease_s=60) == pytest.approx(running["updated_at"] + 60, abs=1)
    s.enqueue(("1", "2"), source="api")
    deferred = s.claim_job("w")
    s.defer_job(deferred["job_id"], "llm_unavailable", delay_s=600)
    [row] = s.jobs("deferred")
    assert s.next_due() == pytest.approx(row["not_before"], abs=1)  # the earliest of the two
    uses = ACTIVITY.uses
    s.next_due()
    assert ACTIVITY.uses == uses + 1  # one statement
    for job in (running, deferred):
        s.finish_job(job["job_id"], "done")
    assert s.next_due() is None


def test_a_worker_puts_back_only_its_own_running_jobs(url):
    s = CaseStore(url)
    for i in range(3):
        s.enqueue(("1", str(i)), source="t")
    mine, theirs, done = s.claim_job("w1"), s.claim_job("w2"), s.claim_job("w1")
    s.finish_job(done["job_id"], "done")
    assert s.requeue_own("w1") == 1
    assert {j["job_id"]: j["status"] for j in s.jobs()} == {
        mine["job_id"]: "queued", theirs["job_id"]: "running", done["job_id"]: "done"}
    assert s.claim_job("w2")["job_id"] == mine["job_id"]


def test_a_claim_that_could_not_commit_leaves_the_connection_usable(tmp_path):
    import sqlite3

    s = CaseStore(tmp_path / "c.db")
    s.enqueue(("1", "2"), source="t")
    s.db.execute("PRAGMA busy_timeout = 50")
    reader = sqlite3.connect(tmp_path / "c.db", isolation_level=None)
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM jobs").fetchall()  # a read transaction: the claim can write but not commit
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        s.claim_job("w")
    reader.execute("COMMIT")
    assert s.claim_job("w")["attempts"] == 1
    assert reader.execute("SELECT status FROM jobs").fetchone()[0] == "running"  # committed, not left open


def test_next_due_is_also_when_a_decision_left_unfinished_can_be_released(url):
    s = CaseStore(url)
    s.create("1:1", "1", "1")
    assert s.next_due() is None
    s.update("1:1", status="deciding")
    assert s.next_due() == pytest.approx(s.get("1:1")["updated_at"] + 300, abs=0.01)
    assert s.release_decisions() == 0
    s._x("UPDATE cases SET updated_at = updated_at - 301")
    assert s.next_due() <= time.time() and s.release_decisions() == 1 and s.next_due() is None
    s.enqueue(("1", "1"), source="api")
    s.update("1:1", status="deciding")
    assert s.next_due() == 0  # the earliest of the two


def test_an_action_is_recorded_once_and_never_after_a_rejection(url):
    s = CaseStore(url)
    s.add_approval("1:2", "eve", "reject")  # another case's rejection does not count
    s.add_approval("1:1", "alice", "approve")
    assert s.add_action("1:1", "contain_account", "AccountUpn", None, "alice") is True
    assert s.add_action("1:1", "isolate_device", "DeviceId", "9", "bob") is False
    s.add_approval("1:1", "bob", "reject")
    assert [(a["action"], a["target_value"], a["approved_by"]) for a in s.actions("1:1")] == [
        ("contain_account", None, "alice")]
    assert s.add_action("1:2", "contain_account", "AccountUpn", "A", "alice") is False and s.actions("1:2") == []


@pytest.mark.parametrize("status, reason, after", [
    ("auto_closed", "model:BenignPositive", "investigating"), ("closed_no_action", None, "investigating"),
    ("escalated", LINKED, "investigating"), ("escalated", "disagrees_with_model", "investigating"),
    ("closed_by_person", LINKED, "investigating"),  # they have changed their mind
    ("escalated", SIMILAR, "investigating"), ("escalated", UNSURE, "investigating"),
    ("closed_by_person", "no_action", "closed_by_person"),
    ("escalated", "no_action", "escalated"), ("escalated", "input_guard:injection", "escalated"),
    ("awaiting_approval", None, "awaiting_approval"), ("actioned", None, "actioned")])
def test_a_found_attack_goes_back_to_the_agents_unless_they_already_looked_for_an_action(url, status, reason, after):
    s = CaseStore(url)
    s.enqueue(("1", "2"), "replay")
    s.finish_job(s.claim_job("w")["job_id"], "done")
    s.create("1:2", "1", "2")
    s.update("1:2", status=status, reason=reason, verdict_json='{"grade": "BenignPositive"}')
    s.attack_found("1:2")
    again, case = after == "investigating", s.get("1:2")
    assert case["status"] == after and (case["verdict_json"] is None) == again
    assert [e["event"] for e in s.audit_log("1:2")] == ["reopened"] * again
    assert [j["reason"] for j in s.jobs("queued")] == [FOUND]  # whatever its status: the worker looks for linked cases


def test_the_agents_look_at_an_attack_from_a_file_only_once_it_is_graded_here(url):
    s = CaseStore(url)
    s.record_grades({"1:2": "TruePositive"}, "alice", "uploader", "upload")
    s.create("1:2", "1", "2", "closed_by_person", GRADED)
    assert not s.reopen("1:2")  # the team knew of it
    s.record_grades({"1:2": "TruePositive"}, "alice", "uploader", "correction")
    assert s.get("1:2")["status"] == "investigating" and s.jobs("queued")[0]["reason"] == FOUND


def test_grades_that_come_together_count_for_each_case_as_if_given_alone(url):
    s = CaseStore(url)
    s.enqueue_all([("1", i) for i in "12345"], "upload:alice")
    for i, status, reason in (("1", "auto_closed", None), ("2", "escalated", None), ("3", "escalated", "llm_unavailable"),
                              ("4", "awaiting_approval", None)):
        s.create(f"1:{i}", "1", i, status, reason)
    grades = {"1:1": "TruePositive", "1:2": "BenignPositive", "1:3": "BenignPositive", "1:4": "FalsePositive", "1:5": "TruePositive"}
    s.record_grades(grades, "alice", "uploader", "upload")
    assert s.own_grades(1) == grades and all(s.audit_log(case)[0]["event"] == "graded" for case in grades)
    assert {c["case_id"]: c["status"] for c in s.list_cases()} == {
        "1:1": "investigating", "1:2": "closed_by_person", "1:3": "escalated", "1:4": "awaiting_approval"}
    assert {j["case_key"]: j["reason"] for j in s.jobs()} == dict.fromkeys(grades) | {"1:1": FOUND}


def test_only_cases_that_closed_without_a_person_are_handed_over_for_another_attack(url):
    s, attack = CaseStore(url), "1:1"
    for i, status in enumerate(("auto_closed", "closed_no_action", "auto_closed", "closed_by_person", "investigating",
                                "awaiting_approval")):
        s.create(f"1:{i + 2}", "1", str(i + 2))
        s.update(f"1:{i + 2}", status=status)
    s.add_label("1:4", "BenignPositive", "carol", "analyst", "spot_check")  # a person looked at this one
    s.create("11:2", "11", "2", "auto_closed")
    assert s.closed("1") == ["2", "3"]
    for _ in range(2):  # a second time changes nothing
        handed = [s.hand_over(f"1:{i}", LINKED, attack=attack) for i in range(2, 9)]
    assert handed == [False] * 7 and [c["case_id"] for c in s.list_cases("escalated")] == ["1:2", "1:3"]
    assert {c["reason"] for c in s.list_cases("escalated")} == {LINKED} and s.closed("1") == []
    [entry] = s.audit_log("1:2")
    assert entry["event"] == "escalated" and json.loads(entry["detail_json"]) == {"reason": LINKED, "attack": attack}


def test_new_alerts_say_whether_a_case_with_a_found_attack_will_be_checked_again(url):
    s = CaseStore(url)
    for i, status in ((2, "actioned"), (3, "closed_no_action")):  # the first only waits for its linked cases
        s.create(f"1:{i}", "1", str(i))
        s.update(f"1:{i}", status=status)
        s.add_label(f"1:{i}", "TruePositive", "alice", "uploader", "correction")
        s.attack_found(f"1:{i}")
    assert s.add_alerts({"1:2": 1, "1:3": 1}) == ["1:2"]


def test_people_find_an_attack_with_their_latest_grade_or_an_approved_action(url):
    s, attack, harmless = CaseStore(url), "TruePositive", "BenignPositive"
    for case, grades in {"1:1": [attack], "1:2": [attack, harmless], "1:3": [harmless, attack], "1:5": [harmless]}.items():
        for g in grades:
            s.add_label(case, g, "carol", "analyst", "correction")
    for case in ("1:4", "1:5", "1:6"):
        s.add_action(case, "contain_account", "AccountUpn", "A", "alice")
    s.create("1:6", "1", "6", "undone")
    s.add_label("11:1", attack, "carol", "analyst", "correction")
    assert s.attacks_found([f"1:{i}" for i in range(1, 7)]) == ["1:1", "1:3", "1:4"] and s.attacks_found([]) == []
    assert sorted(s.found("1")) == ["1", "3", "4"]


def test_an_action_stands_in_the_cases_of_its_organisation_that_have_the_very_same_one(url):
    s, same = CaseStore(url), ("isolate_device", "DeviceName", "72")
    for case, action, status in (
            ("1:1", same, "actioned"), ("1:3", same, "actioned"), ("1:2", same, "actioned"), ("1:4", same, "undone"),
            ("1:5", same, "deciding"), ("1:6", (*same[:2], "73"), "actioned"), ("1:7", ("isolate_device", "DeviceId", "72"), "actioned"),
            ("1:8", ("block_indicator", *same[1:]), "actioned"), ("11:1", same, "actioned")):
        s.create(case, *case.split(":"), status)
        s.add_action(case, *action, "alice")
        time.sleep(.002)  # the Windows clock moves in ~1 ms steps
    assert s.stands_in(s.get("1:1")) == ["1:3", "1:2"]


def test_the_least_sure_of_every_few_cases_that_closed_without_a_person(url):
    s, picked = CaseStore(url), []
    closed = (("1:1", "auto_closed", .01), ("1000000:1", "closed_no_action", .9), ("1:2", "closed_by_person", .8),
              ("1:3", "closed_no_action", .4), ("1:4", "auto_closed", .02), ("1:5", "closed_no_action", .3),
              ("1:6", "awaiting_approval", .7), ("1:7", "auto_closed", .03))
    for case, status, p in closed:
        s.create(case, *case.split(":"))
        s.add_scored(case, "BenignPositive", p, [1.0], "v1")
        s.update(case, status=status)
        picked.append(s.least_sure(every=3))
        time.sleep(.002)  # the Windows clock moves in ~1 ms steps
    # after 1:4 the first three have closed; 1:5 and 1:7 are not three more yet
    assert picked == [None] * 4 + ["1:3"] + [None] * 3
