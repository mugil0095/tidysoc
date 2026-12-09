"""Phase 1 pipeline: features -> encoding -> models -> metrics, SHAP, probabilities, MLflow.

Usage: python -m triagecrew.pipeline --train <parquet> --test <parquet> --out results/phase1
"""

import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import polars as pl

from triagecrew.data.columns import INCIDENT_KEY, LABELS
from triagecrew.features.encoding import apply_target_encoder, fit_target_encoder, oof_target_encode
from triagecrew.features.incident import build_incident_features, fit_vocabs
from triagecrew.model.explain import top_shap_features
from triagecrew.model.metrics import evaluate
from triagecrew.model.train import feature_matrix, predict_proba, split_train_valid, train_models

ENCODED = ("OrgId", "top_detector")
MODELS = ("majority", "logreg", "lgbm")


def _proba_frame(df: pl.DataFrame, proba: np.ndarray) -> pl.DataFrame:
    return df.select(*INCIDENT_KEY, "label").with_columns(
        pl.Series("p_TP", proba[:, 0]), pl.Series("p_BP", proba[:, 1]),
        pl.Series("p_FP", proba[:, 2]), pl.Series("pred", np.asarray(LABELS)[proba.argmax(1)]),
    )


def _start_mlflow(uri: str | None, artifact_dir: Path | None) -> None:
    mlflow.set_tracking_uri(uri or "sqlite:///mlflow.db")
    name = "triagecrew-phase1"
    if mlflow.get_experiment_by_name(name) is None:
        art = (artifact_dir or Path("mlartifacts")).resolve()
        mlflow.create_experiment(name, artifact_location=art.as_uri())
    mlflow.set_experiment(name)


def run(
    train_path: Path,
    test_path: Path,
    out: Path,
    mlflow_uri: str | None = None,
    artifact_dir: Path | None = None,
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    ev_train = pl.scan_parquet(train_path)
    vocabs = fit_vocabs(ev_train)
    feats, rep_train = build_incident_features(ev_train, vocabs)
    test, rep_test = build_incident_features(pl.scan_parquet(test_path), vocabs)
    test = test.filter(pl.col("label").is_not_null())

    train, valid = split_train_valid(feats)
    for col in ENCODED:
        enc = fit_target_encoder(train, col)
        train = oof_target_encode(train, col)
        valid, test = apply_target_encoder(valid, col, enc), apply_target_encoder(test, col, enc)

    models = train_models(train, valid)
    cols = models["features"]
    data = {"valid": feature_matrix(valid, cols), "test": feature_matrix(test, cols)}
    metrics = {
        split: {m: evaluate(y, predict_proba(models[m], X), list(LABELS)) for m in MODELS}
        for split, (X, y) in data.items()
    }
    metrics |= {"grid": models["grid"], "n_features": len(cols), "train_incidents": train.height,
                "valid_incidents": valid.height, "test_incidents": test.height,
                "train_file": str(train_path), "test_file": str(test_path)}

    for split, frame in (("valid", valid), ("test", test)):
        X, _ = data[split]
        _proba_frame(frame, predict_proba(models["lgbm"], X)).write_parquet(out / f"{split}_proba.parquet")
    X20 = data["test"][0][:20]
    shap20 = top_shap_features(models["lgbm_raw"], X20, cols, k=5)
    examples = [{"OrgId": str(o), "IncidentId": str(i), "label": lab, "top_features": s}
                for o, i, lab, s in zip(test["OrgId"][:20], test["IncidentId"][:20],
                                        test["label"][:20], shap20)]

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "data_report.json").write_text(json.dumps(
        {"train": rep_train, "test": rep_test, "vocab_sizes": {k: len(v) for k, v in vocabs.items()}},
        indent=2))
    (out / "shap_examples.json").write_text(json.dumps(examples, indent=2))

    _start_mlflow(mlflow_uri, artifact_dir)
    with mlflow.start_run():
        best = max(models["grid"], key=lambda g: g["valid_macro_f1"])
        mlflow.log_params({k: best[k] for k in ("num_leaves", "learning_rate", "best_iteration")})
        mlflow.log_params({"train_file": str(train_path), "n_features": len(cols)})
        for split in ("valid", "test"):
            for m in MODELS:
                mlflow.log_metric(f"{split}_{m}_macro_f1", metrics[split][m]["macro_f1"])
            mlflow.log_metric(f"{split}_lgbm_tp_missed_rate", metrics[split]["lgbm"]["tp_missed_rate"])
        mlflow.log_artifacts(str(out))
    return metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results/phase1"))
    a = p.parse_args()
    m = run(a.train, a.test, a.out)
    print(json.dumps({k: m["test"][k]["macro_f1"] for k in MODELS}, indent=2))


if __name__ == "__main__":
    main()
