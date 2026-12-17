"""Copies the Phase 1 run's two models and preprocessing files into one portable folder (for containers).

  python scripts/export_model.py            # -> models/phase1/
"""

import json
import shutil
import sqlite3
from importlib.metadata import version
from pathlib import Path

import mlflow
import polars as pl

from triagecrew.crew.cli import _model_info

RESULTS, OUT = Path("results/phase1"), Path("models/phase1")
# varied scores: fast path at p 0.000 (scored 0.284 under other library versions) and crew-routed ones
EXTRA = ("388:313789", "1033:116499", "279:89124")
def model_card(results: Path) -> dict:
    """model.json: the registry's version and the test-split numbers promotion compares (Phase 4)."""
    m, r = (json.loads((results / f).read_text()) for f in ("metrics.json", "router.json"))
    return {"version": "v1", "source": f"results/phase1, MLflow run {m['mlflow_run_id']}",
            "metrics": {"test_macro_f1": m["test"]["lgbm"]["macro_f1"],
                        "test_tp_missed_rate": m["test"]["lgbm"]["tp_missed_rate"],
                        "router": {"max_tp_autoclosed": r["max_tp_autoclosed"], "confidence": r["confidence"],
                                   **{k: r["test"][k] for k in ("threshold", "autoclosed_share",
                                                               "tp_autoclosed_rate")}},
                        "train_file": m["train_file"], "test_incidents": m["test_incidents"]}}


LOCK = ("scikit-learn", "lightgbm", "numpy", "scipy", "skops", "mlflow", "polars", "pyarrow", "pandas", "shap", "duckdb")

if __name__ == "__main__":
    run_id = json.loads((RESULTS / "metrics.json").read_text())["mlflow_run_id"]
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.copytree(RESULTS / "preprocessing", OUT / "preprocessing")
    with sqlite3.connect("mlflow.db") as db:
        for name, loc in db.execute("SELECT name, artifact_location FROM logged_models WHERE source_run_id = ? "
                                    "AND name IN ('lgbm', 'lgbm_raw')", (run_id,)):
            got = mlflow.artifacts.download_artifacts(artifact_uri=loc, dst_path=str(OUT / "_tmp" / name))
            shutil.move(got, OUT / name)
    shutil.rmtree(OUT / "_tmp")
    (OUT / "SOURCE.txt").write_text(f"Phase 1 MLflow run {run_id}; trained on a 25% GUIDE sample (CDLA-Permissive-2.0).\n")
    # the exact versions this model scores correctly with (deployments install these)
    (OUT / "requirements-lock.txt").write_text("".join(f"{p}=={version(p)}\n" for p in LOCK))
    # p(TP) of a few test incidents, re-checked by the worker at start-up
    info = _model_info()
    keys = (pl.scan_parquet("data/processed/evidence_live.parquet").group_by("OrgId", "IncidentId")
            .agg(pl.col("Timestamp").min().alias("t")).sort("t", "OrgId", "IncidentId").head(5).collect())
    picked = [f"{o}:{i}" for o, i, _ in keys.iter_rows()] + list(EXTRA)
    golden = {k: float(info(tuple(k.split(":")))["p_TP"]) for k in picked}
    (OUT / "golden.json").write_text(json.dumps(golden, indent=2))
    (OUT / "model.json").write_text(json.dumps(model_card(RESULTS), indent=2))
    print(sorted(p.name for p in OUT.iterdir()))
