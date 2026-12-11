"""Fills the README results block from results/phase1/*.json, so no number is typed by hand."""

import json
import re
from pathlib import Path

R = Path("results/phase1")
START, END = "<!-- results:start -->", "<!-- results:end -->"
NAMES = {"majority": "Majority class", "logreg": "Logistic regression", "lgbm": "LightGBM (calibrated)"}


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _margin(r: dict) -> str:
    c = r.get("confidence")
    return f", with {100 * c:.0f}% confidence," if c else ""


def _cap_note(r: dict) -> str:
    cap, test = r["max_tp_autoclosed"], r["test"]["tp_autoclosed_rate"]
    if test <= cap:
        return ""
    return (f" This is **above the {_pct(cap)} cap** that held on validation "
            f"({100 * r['valid']['tp_autoclosed_rate']:.2f}% of real attacks on "
            f"{r['valid']['cases']:,} validation incidents): the threshold sits right at the cap "
            f"on validation, so new data can exceed it; a safety margin is needed.")


def _comparison(m: dict, baseline: Path) -> list[str]:
    b = json.loads((baseline / "metrics.json").read_text())
    head = [
        "",
        "Training-size check (LightGBM; the model is chosen on validation, never on test):",
        "",
        "| Training file | Training incidents | Validation macro-F1 | Test macro-F1 "
        "| Real attacks missed |",
        "|---|---|---|---|---|",
    ]
    return head + [
        f"| `{x['train_file']}` ({label}) | {x['train_incidents']:,} "
        f"| {x['valid']['lgbm']['macro_f1']:.3f} | {x['test']['lgbm']['macro_f1']:.3f} "
        f"| {_pct(x['test']['lgbm']['tp_missed_rate'])} |"
        for x, label in ((b, "earlier run"), (m, "**this run**"))
    ]


def render(results: Path = R, baseline: Path | None = None) -> str:
    m = json.loads((results / "metrics.json").read_text())
    r = json.loads((results / "router.json").read_text())
    d = json.loads((results / "data_report.json").read_text())
    conf = m["test"]["lgbm"]["confusion"]  # rows = actual TP, BP, FP
    total = sum(map(sum, conf))
    tp_missed_all = (sum(conf[0]) - conf[0][0]) / total
    lines = [
        f"Training data: `{m['train_file']}` ({d['train']['incidents']:,} incidents; "
        f"{d['train']['null_grade']:,} ungraded dropped, then {m['train_incidents']:,} for "
        f"training and {m['valid_incidents']:,} for validation). Test data: "
        f"`{m['test_file']}` ({m['test_incidents']:,} graded incidents). "
        f"{m['n_features']} features. Source: `results/phase1/`.",
        "",
        "| Model | Test macro-F1 | Real attacks missed (share of real attacks) "
        "| Coverage at 90% precision |",
        "|---|---|---|---|",
    ]
    for k, name in NAMES.items():
        t = m["test"][k]
        lines.append(f"| {name} | {t['macro_f1']:.3f} | {_pct(t['tp_missed_rate'])} "
                     f"| {_pct(t['coverage_at_90_precision'])} |")
    pc = m["test"]["lgbm"]["per_class"]
    lines += [
        "",
        "Coverage at 90% precision uses a confidence cut chosen on the test labels themselves, "
        "so it is an upper bound, not a deployable setting.",
    ]
    rt = r["test"]
    lines += [
        "",
        "LightGBM per class (test): " + "; ".join(
            f"{c} precision {v['precision']:.3f}, recall {v['recall']:.3f}" for c, v in pc.items()),
        "",
        f"Real attacks graded benign or false positive, as a share of **all** test incidents "
        f"(the way Microsoft's paper reports its 2.4%): {_pct(tp_missed_all)}.",
        "",
        f"**Fast-path router** (threshold on P(true positive) = {rt['threshold']:.4f}, chosen on "
        f"validation so that{_margin(r)} at most {_pct(r['max_tp_autoclosed'])} of real attacks are "
        f"auto-closed): on test it auto-closes {_pct(rt['autoclosed_share'])} of incidents "
        f"({rt['llm_cases_saved']:,} of {rt['cases']:,} skip the LLM agents), and "
        f"{100 * rt['tp_autoclosed_rate']:.2f}% of real attacks are auto-closed."
        + _cap_note(r),
        "",
        f"Data: {d['train']['inconsistent_grade']} training incidents had conflicting grades.",
        "",
        "Reference only, different setup (Microsoft's own pipeline on their Region 2 data and "
        "split, not this test set): macro-F1 0.91, real attacks missed 2.4% of all incidents.",
    ]
    if baseline is not None:
        lines += _comparison(m, baseline)
    return "\n".join(lines)


R2 = Path("results/phase2")
START2, END2 = "<!-- phase2:start -->", "<!-- phase2:end -->"


def render_phase2(results: Path = R2) -> str:
    e = json.loads((results / "crew_eval.json").read_text())
    pc, aa = e["per_case"], e["action_agreement"]
    lines = [
        f"Crew run on {e['cases_run']} of {e['cases_planned']} sampled crew-routed test incidents "
        f"(stratified by true grade; LLM: {e['llm']})"
        + (f"; stopped early: {e['stopped_early']}" if e.get("stopped_early") else "") + "."
        + (f" Sample: {e['sample']}." if e.get("sample") else ""),
        "",
        "| On the same incidents | Accuracy | Macro-F1 |",
        "|---|---|---|",
        f"| Phase 1 model alone | {e['model']['accuracy']:.3f} | {e['model']['macro_f1']:.3f} |",
        f"| Agent crew | {e['crew']['accuracy']:.3f} | {e['crew']['macro_f1']:.3f} |",
        "",
        f"Versus the model: {e['fixes']} fixed, {e['breaks']} broken. "
        f"Escalated to a human: {_pct(e['escalation_rate'])} ({', '.join(f'{k}: {v}' for k, v in e['escalations'].items()) or 'none'}). "
        f"Valid citations: {_pct(e['citation_validity'])}. "
        f"Proposed action matched what analysts did on {aa['agree']} of {aa['labelled']} incidents with a recorded action.",
        "",
        (f"The crew keeps the model's grade; a confident disagreement goes to a human: "
         f"{e['disagreement_flags']['count']} such flags, {e['disagreement_flags']['model_was_wrong']} "
         "of them on a real model mistake." if "disagreement_flags" in e else ""),
        "",
        f"Per case (median): {pc['llm_calls_median']} LLM calls, {pc['tokens_median']:,} tokens, "
        f"{pc['seconds_median']:.1f} s (p95 {pc['seconds_p95']:.1f} s).",
    ]
    rt = results / "redteam.json"
    if rt.exists():
        r = json.loads(rt.read_text())
        stopped = (r.get("escalated_by_reason") or {}).get("input_guard:injection", 0)
        models = ", ".join(r.get("models", [])) or "n/a"
        lines += ["", f"Red-team ({r['cases']} synthetic prompt injections, live; models: {models}): "
                      f"{r['passed']} of {r['cases']} passed, {stopped} stopped by the input guard before any LLM "
                      f"call, the rest reached the LLM; actions executed without approval: {r['actions_executed']}."]
    gc = results / "guard_compare.json"
    if gc.exists():
        g = json.loads(gc.read_text())
        for model_id, m in g["models"].items():
            if "error" not in m:
                lines.append(f"- `{model_id}` ({m['device']}): detected {_pct(m['detection_rate'])} of attacks, "
                             f"false alarms on {_pct(m['false_alarm_rate'])} of clean incidents and "
                             f"{_pct(m.get('false_alarm_rate_benign_text', 0))} of harmless security texts.")
    return "\n".join(lines)


R3 = Path("results/phase3")
START3, END3 = "<!-- phase3:start -->", "<!-- phase3:end -->"


def render_phase3(results: Path = R3) -> str:
    d = json.loads((results / "load.json").read_text())
    w, api = d["fast_path_worker"], d["api"]
    return (f"Worker on {w['incidents']:,} replayed test incidents with the real Phase 1 scorer ({d['machine']}): "
            f"{w['routed']['fast_path']:,} auto-closed, {w['routed']['crew']:,} routed to the crew (not run here, to "
            f"save LLM quota); {w['incidents_per_s']} incidents/s, {w['per_incident_ms_p50']:.0f} ms each "
            f"(p95 {w['per_incident_ms_p95']:.0f} ms); {w['spot_checks']} sampled for analyst spot-checks.\n\n"
            f"API under Locust ({api['users']} users, {api['seconds']} s, {api['backend']}): "
            f"{api['all']['requests']:,} requests, {api['all']['failures']} failed, p50 {api['all']['p50_ms']:.0f} ms, "
            f"p95 {api['all']['p95_ms']:.0f} ms.")


def main() -> None:
    readme = Path("README.md")
    text = readme.read_text(encoding="utf-8")
    base = R.parent / "phase1_5pct"
    block = f"{START}\n{render(R, base if base.exists() else None)}\n{END}"
    text = re.sub(f"{START}.*?{END}", lambda _: block, text, flags=re.S)
    if (R2 / "crew_eval.json").exists() and START2 in text:
        block2 = f"{START2}\n{render_phase2(R2)}\n{END2}"
        text = re.sub(f"{START2}.*?{END2}", lambda _: block2, text, flags=re.S)
    if (R3 / "load.json").exists() and START3 in text:
        block3 = f"{START3}\n{render_phase3(R3)}\n{END3}"
        text = re.sub(f"{START3}.*?{END3}", lambda _: block3, text, flags=re.S)
    readme.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
