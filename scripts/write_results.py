"""Fills the README results block from results/phase1/*.json, so no number is typed by hand."""

import json
import re
from pathlib import Path

R = Path("results/phase1")
START, END = "<!-- results:start -->", "<!-- results:end -->"
NAMES = {"majority": "Majority class", "logreg": "Logistic regression", "lgbm": "LightGBM (calibrated)"}


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def render() -> str:
    m = json.loads((R / "metrics.json").read_text())
    r = json.loads((R / "router.json").read_text())
    d = json.loads((R / "data_report.json").read_text())
    conf = m["test"]["lgbm"]["confusion"]  # rows = actual TP, BP, FP
    total = sum(map(sum, conf))
    tp_missed_all = (sum(conf[0]) - conf[0][0]) / total
    lines = [
        f"Trained on a 5% incident sample of GUIDE train ({m['train_incidents']:,} incidents for "
        f"training, {m['valid_incidents']:,} for validation); tested on the **full** GUIDE test "
        f"split ({m['test_incidents']:,} incidents). {m['n_features']} features. "
        f"Source: `results/phase1/`.",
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
        f"{100 * rt['tp_autoclosed_rate']:.2f}% of real attacks are auto-closed.",
        "",
        f"Data: {d['train']['null_grade']:,} sampled training incidents had no grade and were "
        f"dropped; {d['train']['inconsistent_grade']} had conflicting grades.",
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
