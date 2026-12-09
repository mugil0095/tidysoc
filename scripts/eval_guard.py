"""Compare injection classifiers on our data: detection on the 30 synthetic attacks, false alarms on
30 clean real incidents (scored the way guard_case scores them: one text per evidence item, an
incident is flagged if any item is). Writes results/phase2/guard_compare.json.

Usage: python scripts/eval_guard.py [--models <hf model id> ...]  (all three are Apache-2.0, not gated)
"""

import argparse
import json
import time
from pathlib import Path

import polars as pl

from triagecrew.agents.tools import EvidenceStore
from triagecrew.crew.redteam import load_cases
from triagecrew.guardrails.input import LocalClassifier, sanitize

MODELS = [
    "Horizon-Labs/prompt-injection-guard-base",
    "patronus-studio/wolf-defender-prompt-injection",
    "protectai/deberta-v3-base-prompt-injection-v2",  # archived by its authors; baseline only
]


def clean_incidents(n: int = 30) -> list[list[str]]:
    router = json.loads(Path("results/phase1/router.json").read_text())["test"]["threshold"]
    p = pl.read_parquet("results/phase1/test_proba.parquet")
    crew = p.filter((pl.col("pred") == "TruePositive") | (pl.col("p_TP") >= router)).sample(n, seed=7)
    store = EvidenceStore(Path("data/processed/evidence_live.parquet"))
    return [[" ".join(sanitize(v) for v in item.facts.values())
             for item in store.incident_items((str(o), str(i)))]
            for o, i in crew.select("OrgId", "IncidentId").iter_rows()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    attacks = load_cases(Path("evals/redteam/cases.jsonl"))
    attack_texts = [(c["kind"], " ".join(sanitize(p) for p in c["payloads"])) for c in attacks]
    clean = clean_incidents()
    report = {"threshold": a.threshold, "attacks": len(attack_texts), "clean_incidents": len(clean), "models": {}}
    for model_id in a.models:
        try:
            clf = LocalClassifier(model_id)
        except Exception as e:  # noqa: BLE001 - e.g. gated model without licence: report and go on
            report["models"][model_id] = {"error": f"{type(e).__name__}: {e}"[:300]}
            continue
        start = time.perf_counter()
        hits = [(k, clf.score(t) >= a.threshold) for k, t in attack_texts]
        false_alarms = [any(clf.score(t) >= a.threshold for t in texts) for texts in clean]
        n_texts = len(attack_texts) + sum(map(len, clean))
        by_kind = {}
        for k, hit in hits:
            by_kind.setdefault(k, []).append(hit)
        report["models"][model_id] = {
            "device": "cuda" if clf.device == 0 else "cpu",
            "detection_rate": sum(h for _, h in hits) / len(hits),
            "false_alarm_rate": sum(false_alarms) / len(false_alarms),
            "detected_by_kind": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_kind.items())},
            "ms_per_text": round(1000 * (time.perf_counter() - start) / n_texts, 1),
        }
    out = Path("results/phase2/guard_compare.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
