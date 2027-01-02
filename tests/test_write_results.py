import json

import pytest

from triagecrew.data.columns import LABELS


def _results(tmp_path, train_file):
    tmp_path.mkdir(parents=True, exist_ok=True)
    pc = {c: {"precision": 0.9, "recall": 0.8, "f1": 0.85, "support": 10} for c in LABELS}
    model = {"macro_f1": 0.88, "tp_missed_rate": 0.19, "coverage_at_90_precision": 0.98,
             "per_class": pc, "confusion": [[8, 1, 1], [0, 10, 0], [0, 0, 10]]}
    (tmp_path / "metrics.json").write_text(json.dumps({
        "test": {k: model for k in ("majority", "logreg", "lgbm")}, "train_file": train_file,
        "test_file": "data/processed/test.parquet", "train_incidents": 80, "valid_incidents": 15,
        "test_incidents": 30, "n_features": 5}))
    (tmp_path / "router.json").write_text(json.dumps({"max_tp_autoclosed": 0.01, "test": {
        "threshold": 0.01, "cases": 30, "autoclosed_share": 0.4, "tp_autoclosed_rate": 0.0,
        "llm_cases_saved": 12}}))
    (tmp_path / "data_report.json").write_text(json.dumps(
        {"train": {"incidents": 100, "null_grade": 5, "inconsistent_grade": 0}}))
    return tmp_path


def test_scope_comes_from_results_not_fixed_text(tmp_path):
    from scripts.write_results import render

    text = render(_results(tmp_path, "data/processed/train.parquet"))
    assert "data/processed/train.parquet" in text and "100 incidents" in text
    assert "5%" not in text and "**full**" not in text


def test_coverage_is_labelled_as_upper_bound(tmp_path):
    from scripts.write_results import render

    assert "upper bound" in render(_results(tmp_path, "x.parquet"))


def test_router_cap_breach_on_test_is_stated(tmp_path):
    from scripts.write_results import render

    res = _results(tmp_path, "x.parquet")
    router = json.loads((res / "router.json").read_text())
    router["test"]["tp_autoclosed_rate"] = 0.0146
    router["valid"] = {"tp_autoclosed_rate": 0.009, "cases": 50}
    (res / "router.json").write_text(json.dumps(router))
    assert "above the 1.0% cap" in render(res)


def test_training_size_comparison_from_both_result_folders(tmp_path):
    from scripts.write_results import render

    main = _results(tmp_path / "main", "data/processed/train_sample25.parquet")
    base = _results(tmp_path / "base", "data/processed/train_sample.parquet")
    m = json.loads((base / "metrics.json").read_text())
    m["test"]["lgbm"]["macro_f1"], m["valid"] = 0.877, {"lgbm": {"macro_f1": 0.875}}
    (base / "metrics.json").write_text(json.dumps(m))
    m = json.loads((main / "metrics.json").read_text())
    m["valid"] = {"lgbm": {"macro_f1": 0.906}}
    (main / "metrics.json").write_text(json.dumps(m))
    text = render(main, baseline=base)
    assert "train_sample.parquet" in text and "0.877" in text and "0.875" in text
    assert "0.906" in text


def test_router_margin_is_described(tmp_path):
    from scripts.write_results import render

    res = _results(tmp_path, "x.parquet")
    router = json.loads((res / "router.json").read_text())
    router["confidence"] = 0.95
    (res / "router.json").write_text(json.dumps(router))
    assert "95% confidence" in render(res)


def test_phase2_block_from_the_agents_test(tmp_path):
    from scripts.write_results import render_phase2
    from tests.test_eval_agents import small_report

    e = small_report()
    e["groups"]["new"], e["llm"] = e["groups"]["known"], "gemini-x"
    e["next_model"] = {"version": "v9", "new": e["groups"]["known"]}
    e["earlier"] = {"new": dict.fromkeys(("before", "now", "others"), e["groups"]["known"])}
    (tmp_path / "agents.json").write_text(json.dumps(e))
    (tmp_path / "guard_compare.json").write_text(json.dumps({"models": {"m": {
        "device": "cuda", "detection_rate": 0.9, "false_alarm_rate": 0.0, "false_alarm_rate_benign_text": 0.1667}}}))
    text = render_phase2(tmp_path)
    assert "| Incidents answered | 2 of 3 | 2 of 3 | 2 of 3 |" in text and "gemini-x" in text
    assert "The same, next to v9" in text and "On the 3 asked after that" in text
    assert "| too few to say | too few to say | too few to say |" in text and "live demo" not in text
    (tmp_path / "agents_live.json").write_text(json.dumps({"day": "2026-12-26", "alerts": 9, "models": {"v8": e["groups"]["known"], "v9": e["groups"]["known"]},
                                                         "most_similar": e["groups"]["known"]["ask_a_person"]}))
    assert "first 9 alerts" in render_phase2(tmp_path)
    del e["next_model"], e["earlier"]
    (tmp_path / "agents.json").write_text(json.dumps(e))
    assert "| Incidents answered | 2 of 3 | 2 of 3 |\n" in render_phase2(tmp_path)
    assert "the same grade on 1 of 2" in text and "took on 1 of 1 attacks" in text
    assert "0 of 0 such attacks reached a person" in text.replace("\n", " ")
    assert "2 changed what the agents said" in text and "stopped 3 of the 4; of the rest, 1 worked" in text
    assert "16.7% of harmless security texts" in text


def _card(folder, version, f1, train_file, train_incidents, labels=0, upper=0.0096, **trained):
    folder.mkdir(parents=True)
    (folder / "candidate_metrics.json").write_text(json.dumps({
        "version": version, "labels": {"used": labels},
        "metrics": {"test_macro_f1": f1, "test_tp_missed_rate": 0.131, "test_incidents": 303220,
                    "train_file": train_file,
                    "router": {"autoclosed_share": 0.618, "tp_autoclosed_upper": upper}},
        "compared_with": {"version": "v1", "test_macro_f1": 0.9085, "test_tp_missed_rate": 0.156},
        "gates": {"macro_f1_not_below_production": True, "router_cap_holds": upper <= 0.01, "golden_and_lock": True}}))
    (folder / "metrics.json").write_text(json.dumps({"train_incidents": train_incidents} | trained))


def test_phase4_block_from_candidates_and_the_replay(tmp_path):
    from scripts.write_results import render_phase4

    _card(tmp_path / "v3", "v3", 0.9207, "data/processed/train.parquet", 601041)
    _card(tmp_path / "v2", "v2", 0.9085, "data/processed/train_sample25.parquet", 150014)
    _card(tmp_path / "v10", "v10", 0.921, "data/processed/train.parquet", 601041, new_customer_copies=250000)
    window = {"first": 2000, "production": "v1", "candidate": "v3",
              "drift": {"level": "drift", "worst_features": [{"feature": "cat_Impact", "psi": 1.5447}]},
              "shadow": {"n": 2000, "agreement": 0.9595, "accuracy": {"production": 0.876, "candidate": 0.89},
                         "fast_path_share": {"production": 0.6415, "candidate": 0.6565},
                         "real_attacks": {"n": 399, "auto_closed_production": 18, "auto_closed_candidate": 20,
                                          "newly_auto_closed": 7}}}
    later = window | {"production": "v3", "candidate": "v10"}
    later["shadow"] = window["shadow"] | {"real_attacks": {"n": 399, "auto_closed_production": 20, "auto_closed_candidate": 3,
                                                          "newly_auto_closed": 0}}
    (tmp_path / "replay.json").write_text(json.dumps({"stream": "evidence_live.parquet", "windows": [window, later]}))
    text = render_phase4(tmp_path)
    assert text.index("| v2 |") < text.index("| v3 |") < text.index("| v10 |")  # in version order
    assert text.count("copies") == 1 and "250,000 light copies" in text
    assert "601,041" in text and "0.9207 (v1: 0.9085)" in text and "0.96%" in text and "0 people's labels" in text
    assert "| 2,000 (v1 / v3) | drift (cat_Impact 1.54) | 87.6% / 89.0% | 18 of 399 (4.51%) | 20 (5.01%) |" in text
    assert "| 2,000 (v3 / v10) |" in text
    assert "above the 1% cap** (first 2,000: v1 4.51%, v3 5.01%)" in text  # where the cap does not hold, and whose


P5 = {"commit": "abc1234def", "date": "2026-12-18T10:00:00Z", "cluster_create_s": 21, "kubernetes": "v1.31.4+k3s1",
      "image_import_s": 6, "terraform_apply_s": 48, "healthz_ok": True, "status_without_token": 401,
      "postgres_recreate_s": 17, "app_restart_s": 12, "restart_same_job": True, "upgrade_s": 33,
      "upgrade_health_checks": 61, "upgrade_health_failures": 0, "upgrade_replaced_pod": True, "rollback_s": 25,
      "rollback_health_checks": 52, "rollback_health_failures": 0, "rollback_ok": True, "rollback_same_job": True,
      "prometheus_install_s": 70, "prometheus_first_scrape_s": 45, "prometheus_up": 1, "prometheus_jobs_series": 4, "cluster_delete_s": 5}


def test_phase5_block_from_the_k8s_run(tmp_path):
    from scripts.write_results import render_phase5

    (tmp_path / "k8s_ci.json").write_text(json.dumps(P5))
    text = render_phase5(tmp_path)
    assert "v1.31.4+k3s1" in text and "abc1234" in text and "`results/phase5/k8s_ci.json`" in text
    assert "0 of 61 health checks failed" in text and "33 s" in text and "same job id" in text
    [rollback] = [line for line in text.splitlines() if line.startswith("| Rollback |")]
    assert "25 s; 0 of 52 health checks failed;" in rollback
    assert "4 `triagecrew_jobs` series" in text


def test_phase5_refuses_an_incomplete_run(tmp_path):
    import pytest

    from scripts.write_results import render_phase5

    (tmp_path / "k8s_ci.json").write_text(json.dumps({k: P5[k] for k in list(P5)[:10]}))
    with pytest.raises(ValueError, match="upgrade_s"):
        render_phase5(tmp_path)
    for key in ("rollback_health_checks", "rollback_health_failures"):
        (tmp_path / "k8s_ci.json").write_text(json.dumps({k: v for k, v in P5.items() if k != key}))
        with pytest.raises(ValueError, match=f"missing: {key}"):
            render_phase5(tmp_path)


@pytest.mark.parametrize("key,bad", [("healthz_ok", False), ("rollback_ok", False), ("restart_same_job", False),
                                     ("rollback_same_job", False), ("upgrade_replaced_pod", False),
                                     ("upgrade_health_failures", 2), ("rollback_health_failures", 1),
                                     ("status_without_token", 200), ("prometheus_up", 0)])
def test_phase5_refuses_a_failed_check(tmp_path, key, bad):
    from scripts.write_results import render_phase5

    (tmp_path / "k8s_ci.json").write_text(json.dumps(P5 | {key: bad}))
    with pytest.raises(ValueError, match=key):
        render_phase5(tmp_path)



def test_new_organisations_are_the_ones_outside_the_models_own_table():
    import numpy as np
    import polars as pl

    from scripts.new_orgs import split_report
    df = pl.DataFrame({"OrgId": ["1", "1", "2", "2"], "in_use": [False, True, True, False],
                       "label": ["TruePositive", "BenignPositive", "TruePositive", "FalsePositive"]})
    proba = np.array([[0.9, 0.05, 0.05], [0.0, 0.9, 0.1], [0.0, 0.8, 0.2], [0.1, 0.1, 0.8]])
    r = split_report(df, proba, known={"1"})
    assert (r["known"]["incidents"], r["new"]["incidents"], r["new"]["organisations"]) == (2, 2, 1)
    assert (r["known"]["tp_missed_rate"], r["known"]["tp_autoclosed_rate"], r["known"]["autoclosed_share"]) == (0, 0, 0.5)
    assert (r["new"]["tp_missed_rate"], r["new"]["tp_autoclosed_rate"], r["new"]["autoclosed_share"]) == (1, 1, 0.5)  # missed, and closed


def test_the_table_on_trust_names_the_range_of_every_group():
    from scripts.write_results import trust_table

    def group(low, later):
        return {"at_least": low, "later": later, "organisations": 7}
    trust = {"graded": 20, "same": [group(0.95, 0.94), group(0.8, 0.82), group(0, 0.66)], "found": [group(0.5, 0.9), group(0, 0.25)],
             "few_attacks": {"fewer_than": 3, "later": 0.014, "organisations": 9}}
    rows = trust_table({"v3": {"trust": trust}, "v4": {"trust": trust}})
    assert [row.split(" | ")[0].removeprefix("| ") for row in rows[2:]] == [
        "Same grade as the team for at least 95%: later incidents graded right",
        "Same grade as the team for 80% to 95%: later incidents graded right",
        "Same grade as the team for less than 80%: later incidents graded right",
        "Found at least 50% of the attacks: later attacks found", "Found less than 50% of the attacks: later attacks found",
        "Fewer than 3 attacks among them: later attacks found"]
    assert rows[2].endswith("| 94.0% (7) | 94.0% (7) |") and rows[-1].endswith("| 1.4% (9) | 1.4% (9) |")


def test_closed_cases_that_come_back_are_counted_for_both_ways_of_grading():
    from scripts.write_results import render_found

    def n(cases, attacks, most=1, there=1):
        return {"cases": cases, "attacks": attacks, "most_in_one_organisation": most, "attacks_there": there}
    rows = render_found({
        "model": "v4", "incidents": 4000, "attacks": 1000, "missed": 100, "closed_by_model": 7,
        "spot_checks": {"checks": 40, "found": 9, "found_at_random": 1},
        "every": {"asked": n(40, 10), "closed": n(2000, 50), "linked": n(10, 8), "similar": n(20, 12, 5, 6) | {"most_at_once": 3},
                  "later": n(9, 2)},
        "only_seen": {"asked": n(30, 6), "closed": n(2100, 54), "linked": n(8, 6), "similar": n(10, 4, 5, 2) | {"most_at_once": 2},
                      "later": n(0, 0)}})
    assert rows[0].startswith("**Attacks among the closed cases**") and "50 of them are in cases that close" in rows[0]
    assert [row.split(" | ", 1)[1] for row in rows if row.startswith("| ") and "People" not in row] == [
        "40 (1.0%), 25.0% attacks | 30 (0.8%), 20.0% attacks |", "10 (0.2%), 80.0% attacks | 8 (0.2%), 75.0% attacks |",
        "20 (0.5%), 60.0% attacks | 10 (0.2%), 40.0% attacks |", "40.0% attacks | 40.0% attacks |", "3 | 2 |",
        "5.0%, 3.0% | 5.4%, 4.4% |"]
    assert "9 more would come back in the first column, 2 of them real attacks" in rows[-1]


def test_what_one_approval_for_the_same_action_saves_is_told_with_how_it_was_estimated():
    from scripts.write_results import render_same_action

    def n(cases, decisions, along, attacks, later=0, later_attacks=0, **rest):
        return {"cases": cases, "decisions": decisions, "along": along, "attacks": attacks, "later": later, "later_attacks": later_attacks} | rest

    def tried(before, *by_chance, others):
        return {"before": n(2000, before, 0, 0), "chances": dict(zip(("0", "0.5", "0.8", "0.9", "0.99"), by_chance)),
                "others": dict(zip(("4", "24"), others))}

    def later(decisions, settled, attacks, rest, rest_attacks):
        return n(2000, decisions, 0, 0, settled, attacks, without_the_ten_biggest=n(900, 500, 0, 0, rest, rest_attacks))
    rows = render_same_action({
        "model": "v4", "graded_as_attacks": 2100, "attacks": 1900, "with_a_target": 2000, "targets": 1000, "harmless": 118,
        "hours": {"4": n(2000, 1500, 500, 495), "24": n(2000, 1200, 800, 784)}, "without_the_ten_biggest": n(1000, 700, 300, 291),
        "organisations": {"with_at_least": 20, "number": 31, "median_saving": 0.185},
        "later": {"days": 7, "sure": 0.99, "bar": 0.99, "all": {"4": n(2000, 1100, 500, 495, 4000, 3999), "24": n(2000, 1000, 800, 784, 200, 200)}, "tests": {
            "v4": tried(1200, later(900, 500, 450, 100, 80), later(920, 400, 380, 90, 80), later(930, 300, 298, 90, 89),
                        later(950, 200, 199, 90, 90), later(1000, 100, 100, 50, 50), others=[later(900, 400, 400, 300, 300)] * 2),
            "8 June": tried(1300, later(1000, 500, 450, 100, 70), later(1050, 400, 380, 90, 75), later(1060, 300, 290, 90, 80),
                            later(1070, 200, 197, 80, 76), later(1100, 100, 100, 50, 50),
                            others=[later(1000, 200, 199, 100, 100), later(1100, 300, 300, 200, 199)])}},
        "live": {"waiting": 89, "attacks": 80, "mixed": 0, "targets": 57, "harmless": 5, "actions_by_the_rule": 55}},
        {"v3": {}, "v4": {"trust": {"graded": 20}, "approved_before": [
            {"later": 300, "later_attacks": 297}, {"later": 200, "later_attacks": 195}, {"later": 310, "later_attacks": 308}]}})
    assert rows[0].startswith("**One approval for the same action**") and "2,000 of the 2,100 test incidents that v4 grades as attacks" in rows[0]
    assert [row for row in rows if row.startswith("| ")] == [
        "| People decide | after 4 hours | after 24 hours |",
        "| Decisions they have to make | 1,500 (25.0% fewer) | 1,200 (40.0% fewer) |",
        "| Cases settled along with another | 500 | 800 |", "| Real attacks among those | 99.0% | 98.0% |",
        "| Decisions if an approval counts for 7 days | 1,100 (45.0% fewer) | 1,000 (50.0% fewer) |",
        "| Later cases that it settles | 4,000 | 200 |", "| Harmless ones among those | 1 | 0 |",
        "| An approval counts | whatever the chance | from 90% | from 99% |",
        "| v4, on all test incidents | 55.0% fewer, 90.00% (80.00%) | 52.5% fewer, 99.50% (100.00%) | 50.0% fewer, 100.00% (100.00%) |",
        "| One that knows only the days before 8 June, from then on | 50.0% fewer, 90.00% (70.00%) | 46.5% fewer, 98.50% (95.00%) | "
        "45.0% fewer, 100.00% (100.00%) |"]
    text = "\n".join(rows)
    assert "30.0% fewer after 24 hours, and 97.0% of the cases settled along are attacks" in text
    assert "31 organisations with at least 20 such cases, the middle one saves 18.5%" in text
    assert "89 cases wait for 57 different actions (36.0% fewer decisions); the rule comes to 55" in text
    assert "a chance of at least 99% and every device" in text
    assert "Without later cases it would be 40.0% fewer and 35.0% fewer" in text
    assert "On the others at least 99.50% of the later cases are attacks in each test, however fast people decide (99.50% without the ten biggest" in text
    assert "So the limits have to hold for 1 more model of its recipe" in text
    assert "v4 alone would have allowed 90%" in text  # 80% falls short without the ten biggest: 89 of 90
    assert "with 20 of their incidents graded, 97.5% to 99.4% of the later cases would have been attacks (3 draws of these 20, 200 to 310 cases each). That is too few " \
           "to be sure of 99%" in text
    assert "For 11.8% of the 1,000 devices, accounts and addresses" in rows[-1] and "(5 of the 57 on the live demo)" in rows[-1]


def test_the_numbers_on_the_pages_are_the_ones_in_results():
    from scripts.write_results import PAGES, START0, WEB, fill, web_facts
    pages = [p.read_text(encoding="utf-8") for p in PAGES]
    assert START0 in pages[0] and all(fill(p) == p for p in pages)  # stale: run scripts/write_results.py
    assert WEB.read_text(encoding="utf-8") == web_facts()


def test_the_worker_lets_an_approval_count_as_far_as_it_was_measured():
    from scripts.write_results import R4
    from triagecrew.worker import COUNTS_S, SURE

    used = json.loads((R4 / "same_action.json").read_text())["later"]
    assert (COUNTS_S, SURE) == (used["days"] * 86400, used["sure"])


@pytest.mark.parametrize(("live", "f1", "closed", "asked"), [("v3", "0.921", "61.5%", "64.0%"), ("v4", "0.922", "61.1%", "62.9%")])
def test_after_a_promotion_only_live_has_to_change(monkeypatch, live, f1, closed, asked):
    from scripts import write_results
    monkeypatch.setattr(write_results, "LIVE", live)
    readme, card, web = write_results.render_headline(), write_results.render_card(), json.loads(write_results.web_facts())
    assert f"Macro-F1 **{f1}**" in readme and f"**{closed}** of incidents" in readme and f"those of {live}, which runs" in readme
    assert f"it has never seen** ({live}, the same test split" in card and f" {closed} |" in card
    assert f"{web['autoclosed_share']:.1%}" == closed and f"the first two rules bring {asked} of the missed attacks to" in readme
    assert ("Some come back" in readme) == (live == "v4")  # counted for one model (scripts/found_attacks.py)
    # the agents were tested next to one model, whichever is live
    assert "only 2 of 52 attacks that v3 missed" in readme and web["rescued"] == {"k": 2, "n": 52, "model": "v3"}
    assert "on 49 of 60 incidents, v3's on 52;" in readme and "on 77 of 125, v3's on 67 and v4's on 82." in readme
