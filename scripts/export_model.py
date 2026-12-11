"""Copies the Phase 1 run's two models and preprocessing files into one portable folder (for containers).

  python scripts/export_model.py            # -> models/phase1/
"""

import json
import shutil
import sqlite3
from pathlib import Path

import mlflow

RESULTS, OUT = Path("results/phase1"), Path("models/phase1")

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
    print(sorted(p.name for p in OUT.iterdir()))
