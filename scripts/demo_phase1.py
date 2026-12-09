"""Live Phase 1 demo: score random real GUIDE test incidents with the saved model.

Usage: python scripts/demo_phase1.py [--n 12] [--seed 7]
"""

import argparse
import json
import random
import time
from pathlib import Path

import polars as pl

from triagecrew.data.columns import INCIDENT_KEY, TP
from triagecrew.score import load_scorer

RESULTS = Path("results/phase1")
TEST = Path("data/processed/test.parquet")
SHORT = {"TruePositive": "TP real attack", "BenignPositive": "BP benign", "FalsePositive": "FP false alarm"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    seed = a.seed if a.seed is not None else random.randint(0, 99_999)

    run_id = json.loads((RESULTS / "metrics.json").read_text())["mlflow_run_id"]
    print(f"Loading saved model from MLflow run {run_id} ...")
    scorer = load_scorer(RESULTS, run_id)
    print(f"Router threshold: auto-close if not predicted TP and P(TP) < {scorer.threshold:.4f}\n")

    keys = (
        pl.scan_parquet(TEST).filter(pl.col("IncidentGrade").is_not_null())
        .select(INCIDENT_KEY).unique().collect().sort(INCIDENT_KEY).sample(a.n, seed=seed)
    )
    evidence = pl.scan_parquet(TEST).join(keys.lazy(), on=INCIDENT_KEY, how="semi")
    start = time.perf_counter()
    scored = scorer.score(evidence)
    ms = (time.perf_counter() - start) * 1000

    view = scored.sort("p_TP", descending=True).select(
        "IncidentId",
        "n_alerts",
        pl.col("label").replace_strict(SHORT).alias("true grade"),
        pl.col("pred").replace_strict(SHORT).alias("model says"),
        pl.col("p_TP").round(3).alias("P(attack)"),
        pl.col("route").replace_strict({"fast_path": "auto-close", "crew": "-> agents"}),
        (pl.col("label") == pl.col("pred")).replace_strict({True: "yes", False: "NO"}).alias("ok"),
        pl.col("top_features").list.join(", ").alias("top reasons (SHAP)"),
    )
    with pl.Config(tbl_formatting="ASCII_MARKDOWN", tbl_rows=100, tbl_cols=20, tbl_width_chars=260,
                   fmt_str_lengths=80, tbl_hide_column_data_types=True, tbl_hide_dataframe_shape=True):
        print(view)

    ref = pl.read_parquet(RESULTS / "test_proba.parquet").join(scored, on=INCIDENT_KEY, suffix="_live")
    diff = (ref["p_TP"] - ref["p_TP_live"]).abs().max()
    closed = scored.filter(pl.col("route") == "fast_path")
    print(f"\nSeed {seed}: scored {scored.height} incidents in {ms:.0f} ms (features + model + SHAP)")
    print(f"Correct: {(scored['label'] == scored['pred']).sum()} / {scored.height}")
    print(f"Router: {closed.height} auto-closed, {scored.height - closed.height} sent to agents; "
          f"real attacks auto-closed: {(closed['label'] == TP).sum()}")
    print(f"Matches the pipeline's saved scores: {'yes' if diff < 1e-9 else 'NO'} (max diff {diff:.1e})")


if __name__ == "__main__":
    main()
