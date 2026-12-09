"""Fills the README results block from results/phase1/*.json, so no number is typed by hand."""

import json
import re
from pathlib import Path

R = Path("results/phase1")
START, END = "<!-- results:start -->", "<!-- results:end -->"
NAMES = {"majority": "Majority class", "logreg": "Logistic regression", "lgbm": "LightGBM (calibrated)"}


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _cap_note(r: dict) -> str:
    cap, test = r["max_tp_autoclosed"], r["test"]["tp_autoclosed_rate"]
    if test <= cap:
        return ""
    return (f" This is **above the {_pct(cap)} cap** that held on validation "
            f"({100 * r['valid']['tp_autoclosed_rate']:.2f}% of real attacks on "
            f"{r['valid']['cases']:,} validation incidents): the validation set is too small for "
            f"the cap to be reliable.")


def render(results: Path = R) -> str:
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
        f"validation so that at most {_pct(r['max_tp_autoclosed'])} of real attacks are "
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
    return "\n".join(lines)


def main() -> None:
    readme = Path("README.md")
    text = readme.read_text(encoding="utf-8")
    block = f"{START}\n{render()}\n{END}"
    readme.write_text(re.sub(f"{START}.*?{END}", lambda _: block, text, flags=re.S), encoding="utf-8")


if __name__ == "__main__":
    main()
