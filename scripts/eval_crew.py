"""Run the crew on a stratified sample of crew-routed GUIDE test incidents and measure it against
the Phase 1 model on the same incidents. Uses the real LLM (Ollama Cloud) and guard: needs
OLLAMA_API_KEY and the user's yes. Writes results/phase2/crew_eval.json.

Usage: python scripts/eval_crew.py [--n 60] [--seed 7]
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

LABELS = ["TruePositive", "BenignPositive", "FalsePositive"]
ACTION = {"ContainAccount": "contain_account", "IsolateDevice": "isolate_device"}


def summarise(records: list[dict], planned: int, llm: str, stopped_early: str | None = None) -> dict:
    judged = [r for r in records if r["crew_grade"]]
    y = [r["true"] for r in judged]

    def scores(preds):
        if not judged:
            return {"accuracy": 0.0, "macro_f1": 0.0}
        return {"accuracy": accuracy_score(y, preds),
                "macro_f1": f1_score(y, preds, labels=LABELS, average="macro", zero_division=0)}

    escalated = [r for r in records if r["status"] == "escalated"]
    reasons: dict[str, int] = {}
    for r in escalated:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    labelled = [r for r in records if r["analyst_action"] in ACTION and r["proposed_action"]]

    def med(k):
        return statistics.median(r[k] for r in records) if records else 0

    return {
        "cases_planned": planned, "cases_run": len(records), "stopped_early": stopped_early, "llm": llm,
        "crew": scores([r["crew_grade"] for r in judged]), "model": scores([r["model_pred"] for r in judged]),
        "fixes": sum(r["model_pred"] != r["true"] and r["crew_grade"] == r["true"] for r in judged),
        "breaks": sum(r["model_pred"] == r["true"] and r["crew_grade"] != r["true"] for r in judged),
        "escalations": reasons, "escalation_rate": len(escalated) / len(records) if records else 0.0,
        "disagreement_flags": {
            "count": sum(r["reason"] == "disagrees_with_model" for r in escalated),
            "model_was_wrong": sum(r["reason"] == "disagrees_with_model" and r["model_pred"] != r["true"]
                                   for r in escalated)},
        "citation_validity": 1 - reasons.get("citations", 0) / max(1, len(judged) + reasons.get("citations", 0)),
        "action_agreement": {"labelled": len(labelled),
                             "agree": sum(ACTION[r["analyst_action"]] == r["proposed_action"] for r in labelled)},
        "per_case": {"llm_calls_median": med("llm_calls"), "tokens_median": med("tokens"),
                     "seconds_median": med("seconds"),
                     "seconds_p95": sorted(r["seconds"] for r in records)[int(0.95 * (len(records) - 1))] if records else 0},
    }


class Counting:
    """Wraps the LLM to count calls and tokens per case."""

    def __init__(self, llm):
        self.llm, self.calls, self.tokens = llm, 0, 0

    def structured(self, system, user, schema, budget):
        before = budget.tokens
        try:
            return self.llm.structured(system, user, schema, budget)
        finally:
            self.calls += 1
            self.tokens += budget.tokens - before


def main() -> None:
    import os

    import polars as pl

    from triagecrew.crew.cli import _model_info, _store
    from triagecrew.crew.graph import build_crew, run_case
    from triagecrew.crew.store import CaseStore
    from triagecrew.guardrails.input import DEFAULT_GUARD_MODEL, LocalClassifier, PromptGuard
    from triagecrew.llm.client import build_llm_from_env

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--allow-backup", action="store_true", help="let the local model answer when the cloud fails")
    a = ap.parse_args()
    out = Path("results/phase2")
    out.mkdir(parents=True, exist_ok=True)

    threshold = json.loads(Path("results/phase1/router.json").read_text())["test"]["threshold"]
    p = pl.read_parquet("results/phase1/test_proba.parquet")
    crew = p.filter((pl.col("pred") == "TruePositive") | (pl.col("p_TP") >= threshold))
    per = a.n // 3
    actions = (pl.scan_parquet("data/processed/test.parquet")
               .filter(pl.col("ActionGrouped").is_not_null())
               .group_by("OrgId", "IncidentId").agg(pl.col("ActionGrouped").mode().first())
               .collect())
    crew = crew.join(actions, on=["OrgId", "IncidentId"], how="left")
    # half the real attacks come from incidents where analysts recorded an action, so action
    # agreement can be measured (few incidents have one); stated in the summary
    tp = crew.filter(pl.col("label") == "TruePositive")
    with_action = tp.filter(pl.col("ActionGrouped").is_not_null())
    k = min(per // 2, with_action.height)
    parts = [with_action.sample(k, seed=a.seed),
             tp.filter(pl.col("ActionGrouped").is_null()).sample(per - k, seed=a.seed)]
    parts += [crew.filter(pl.col("label") == g).sample(per, seed=a.seed) for g in LABELS[1:]]
    sample = pl.concat(parts)

    os.environ.setdefault("GEMINI_MODEL", "gemini-3.1-flash-lite")  # fast on the free tier (500 requests/day)
    base = build_llm_from_env()
    base.retries, base.backoff = 4, (5.0, 15.0, 30.0, 60.0)  # free tier: ride out 503 overload spells
    if not a.allow_backup:  # results must come from one model, not a silent mix
        base.providers[1] = ("backup", None)
    llm = Counting(base)
    guard = PromptGuard(LocalClassifier(os.environ.get("GUARD_MODEL", DEFAULT_GUARD_MODEL)))
    cases = CaseStore(out / "eval_cases.db")
    graph = build_crew(_store(), cases, llm, guard, _model_info(), out / "eval_checkpoints.db")
    records, unavailable_in_a_row, stopped = [], 0, None
    for row in sample.iter_rows(named=True):
        key = (str(row["OrgId"]), str(row["IncidentId"]))
        llm.calls = llm.tokens = 0
        start = time.perf_counter()
        status = run_case(graph, cases, key)
        case = cases.get(f"{key[0]}:{key[1]}")
        verdict = json.loads(case["verdict_json"]) if case.get("verdict_json") else None
        proposal = json.loads(case["proposal_json"]) if case.get("proposal_json") else None
        records.append({"key": ":".join(key), "true": row["label"], "model_pred": row["pred"],
                        "crew_grade": verdict["grade"] if verdict and status != "escalated" else None,
                        "status": status, "reason": case.get("reason"),
                        "proposed_action": proposal["action"] if proposal else None,
                        "analyst_action": row.get("ActionGrouped"), "llm_calls": llm.calls, "tokens": llm.tokens,
                        "seconds": round(time.perf_counter() - start, 2)})
        print(records[-1])
        unavailable_in_a_row = unavailable_in_a_row + 1 if case.get("reason") == "llm_unavailable" else 0
        if unavailable_in_a_row >= 3:
            stopped = "llm_unavailable x3 (provider limits)"
            break
    label = base.label if a.allow_backup else base.label.split(";")[0] + " (cloud only)"
    summary = summarise(records, a.n, label, stopped) | {"calls_by_provider": base.calls_by_provider,
              "sample": f"seed {a.seed}; {per} per true grade; {k} of the real attacks have a recorded analyst action"}
    (out / "crew_eval.json").write_text(json.dumps(summary, indent=2))
    (out / "crew_eval_cases.json").write_text(json.dumps(records, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
