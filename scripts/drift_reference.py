"""Training profile for drift checks, saved inside the model bundle (the deployed app has no training data).

  python scripts/drift_reference.py      # data/processed/train_sample25.parquet -> models/phase1/drift_reference.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from triagecrew.data.columns import LABELS
from triagecrew.drift import profile
from triagecrew.model.train import predict_proba
from triagecrew.score import load_bundle


def write_reference(bundle: Path, sample: Path) -> dict:
    scorer = load_bundle(bundle)
    _, X = scorer.matrix(pl.scan_parquet(sample))
    preds = np.asarray(LABELS)[predict_proba(scorer.model, X).argmax(axis=1)]  # the model's mix, as live is measured
    ref = profile(X, preds, scorer.columns) | {"source": f"{sample.name}, {len(X)} incidents"}
    (bundle / "drift_reference.json").write_text(json.dumps(ref, separators=(",", ":")))
    return ref


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=Path, default=Path("data/processed/train_sample25.parquet"))
    ap.add_argument("--bundle", type=Path, default=Path("models/phase1"))
    a = ap.parse_args()
    ref = write_reference(a.bundle, a.sample)
    print(ref["n"], ref["pred_mix"])
