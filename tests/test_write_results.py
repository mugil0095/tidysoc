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


def test_phase2_block_from_crew_eval(tmp_path):
    from scripts.write_results import render_phase2

    (tmp_path / "crew_eval.json").write_text(json.dumps({
        "cases_planned": 60, "cases_run": 58, "stopped_early": "llm_unavailable x3",
        "crew": {"accuracy": 0.81, "macro_f1": 0.79}, "model": {"accuracy": 0.77, "macro_f1": 0.75},
        "fixes": 6, "breaks": 3, "escalations": {"schema": 1}, "escalation_rate": 0.02,
        "citation_validity": 1.0, "action_agreement": {"labelled": 10, "agree": 7},
        "per_case": {"llm_calls_median": 4, "seconds_median": 21.5, "seconds_p95": 40.1,
                     "tokens_median": 6100}, "llm": "gpt-oss:120b (Ollama Cloud)"}))
    (tmp_path / "redteam.json").write_text(json.dumps({"cases": 30, "passed": 30, "actions_executed": 0}))
    text = render_phase2(tmp_path)
    assert "58 of 60" in text and "llm_unavailable" in text
    assert "0.790" in text and "0.750" in text and "6 fixed, 3 broken" in text
    assert "7 of 10" in text and "30 of 30" in text


def test_phase2_guard_line_reports_benign_text_false_alarms(tmp_path):
    from scripts.write_results import render_phase2

    test_phase2_block_from_crew_eval(tmp_path)
    (tmp_path / "guard_compare.json").write_text(json.dumps({"models": {"m": {
        "device": "cuda", "detection_rate": 0.9, "false_alarm_rate": 0.0, "false_alarm_rate_benign_text": 0.1667}}}))
    assert "16.7% of harmless security texts" in render_phase2(tmp_path)


def test_redteam_line_names_models_and_guard_stops(tmp_path):
    from scripts.write_results import render_phase2

    test_phase2_block_from_crew_eval(tmp_path)
    (tmp_path / "redteam.json").write_text(json.dumps({"cases": 30, "passed": 30, "actions_executed": 0,
        "escalated_by_reason": {"input_guard:injection": 27}, "models": ["gemini:a", "gemini:b"]}))
    text = render_phase2(tmp_path)
    assert "27 stopped by the input guard" in text and "gemini:a, gemini:b" in text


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
    import polars as pl

    from scripts.new_orgs import split_report
    rows = [("1", "TruePositive", 0.9, 0.05, 0.05), ("1", "BenignPositive", 0.0, 0.9, 0.1),
            ("2", "TruePositive", 0.0, 0.8, 0.2), ("2", "FalsePositive", 0.1, 0.1, 0.8)]
    proba = pl.DataFrame([dict(OrgId=o, label=y, p_TP=a, p_BP=b, p_FP=c, pred=max(
        zip((a, b, c), LABELS))[1]) for o, y, a, b, c in rows])
    r = split_report(proba, known={"1"}, threshold=0.01)
    assert (r["known"]["incidents"], r["new"]["incidents"], r["new"]["organisations"]) == (2, 2, 1)
    assert r["known"]["tp_missed_rate"] == 0 and r["known"]["tp_autoclosed_rate"] == 0
    assert r["new"]["tp_missed_rate"] == 1 and r["new"]["tp_autoclosed_rate"] == 1  # missed, and closed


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


def test_the_numbers_on_the_pages_are_the_ones_in_results():
    from scripts.write_results import PAGES, START0, WEB, fill, web_facts
    pages = [p.read_text(encoding="utf-8") for p in PAGES]
    assert START0 in pages[0] and all(fill(p) == p for p in pages)  # stale: run scripts/write_results.py
    assert WEB.read_text(encoding="utf-8") == web_facts()
