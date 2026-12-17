"""Copies a pipeline run's two models and preprocessing files into one portable folder (for containers).

  python scripts/export_model.py            # results/phase1 -> models/phase1/ (v1)
"""

import json
import re
import shutil
import sqlite3
from importlib.metadata import version as installed
from pathlib import Path

import mlflow
import polars as pl

from triagecrew.crew import cli

RESULTS, OUT = Path("results/phase1"), Path("models/phase1")
# varied scores: fast path at p 0.000 (scored 0.284 under other library versions) and crew-routed ones
EXTRA = ("388:313789", "1033:116499", "279:89124")
LOCK = ("scikit-learn", "lightgbm", "numpy", "scipy", "skops", "mlflow", "polars", "pyarrow", "pandas", "shap", "duckdb")


def model_card(results: Path, version: str = "v1") -> dict:
    """model.json: the registry's version and the test-split numbers promotion compares (Phase 4)."""
    m, r = (json.loads((results / f).read_text()) for f in ("metrics.json", "router.json"))
    return {"version": version, "source": f"{results.as_posix()}, MLflow run {m['mlflow_run_id']}",
            "metrics": {"test_macro_f1": m["test"]["lgbm"]["macro_f1"],
                        "test_tp_missed_rate": m["test"]["lgbm"]["tp_missed_rate"],
                        "router": {"max_tp_autoclosed": r["max_tp_autoclosed"], "confidence": r["confidence"],
                                   **{k: r["test"][k] for k in ("threshold", "autoclosed_share",
                                                               "tp_autoclosed_rate")}},
                        "train_file": m["train_file"], "test_incidents": m["test_incidents"]}}


def export(results: Path, out: Path, version: str, note: str, mlflow_db: Path = Path("mlflow.db"),
           golden_extra: tuple = EXTRA) -> dict:
    """The bundle the worker loads: models, preprocessing, version lock, golden scores and model.json."""
    run_id = json.loads((results / "metrics.json").read_text())["mlflow_run_id"]
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(results / "preprocessing", out / "preprocessing")
    with sqlite3.connect(mlflow_db) as db:
        for name, loc in db.execute("SELECT name, artifact_location FROM logged_models WHERE source_run_id = ? "
                                    "AND name IN ('lgbm', 'lgbm_raw')", (run_id,)):
            got = mlflow.artifacts.download_artifacts(artifact_uri=loc, dst_path=str(out / "_tmp" / name))
            shutil.move(got, out / name)
            mlmodel = out / name / "MLmodel"  # MLflow records this machine's folder: not needed to load, kept private
            mlmodel.write_text(re.sub(r"(?m)^artifact_path: .*$", f"artifact_path: {name}", mlmodel.read_text()))
    shutil.rmtree(out / "_tmp")
    (out / "SOURCE.txt").write_text(f"{note}, MLflow run {run_id}; GUIDE data (CDLA-Permissive-2.0).\n")
    # the exact versions this model scores correctly with (deployments install these)
    (out / "requirements-lock.txt").write_text("".join(f"{p}=={installed(p)}\n" for p in LOCK))
    # p(TP) of a few live incidents, re-checked by the worker at start-up
    info = cli._model_info(out)
    keys = (pl.scan_parquet(cli.PROCESSED / "evidence_live.parquet").group_by("OrgId", "IncidentId")
            .agg(pl.col("Timestamp").min().alias("t")).sort("t", "OrgId", "IncidentId").head(5).collect())
    picked = [f"{o}:{i}" for o, i, _ in keys.iter_rows()] + list(golden_extra)
    golden = {k: float(info(tuple(k.split(":")))["p_TP"]) for k in picked}
    (out / "golden.json").write_text(json.dumps(golden, indent=2))
    card = model_card(results, version)
    (out / "model.json").write_text(json.dumps(card, indent=2))
    return card


if __name__ == "__main__":
    export(RESULTS, OUT, "v1", "Phase 1; trained on a 25% GUIDE sample")
    print(sorted(p.name for p in OUT.iterdir()))
