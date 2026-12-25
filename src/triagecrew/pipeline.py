"""Phase 1 pipeline: features -> encoding -> models -> metrics, SHAP, probabilities, MLflow.

Usage: python -m triagecrew.pipeline --train <parquet> --test <parquet> --out results/phase1
"""

import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import polars as pl

from triagecrew.data.columns import INCIDENT_KEY, LABELS, TP
from triagecrew.data.contract import check_evidence
from triagecrew.features.encoding import (
    apply_target_encoder,
    as_new_customers,
    by_value,
    fit_target_encoder,
    oof_target_encode,
)
from triagecrew.features.incident import build_incident_features, fit_vocabs
from triagecrew.model.explain import top_shap_features
from triagecrew.model.metrics import evaluate
from triagecrew.model.train import feature_matrix, predict_proba, split_train_valid, train_models
from triagecrew.router.threshold import CAP_CONFIDENCE, MAX_TP_AUTOCLOSED, choose_threshold, router_report

ENCODED = ("OrgId", "top_detector")
# What each copy of a training incident "from a new customer" counts. Together about 5% of the training weight: enough to do
# better at new customers, with no loss at the known ones (docs/model-card.md).
NEW_CUSTOMER_WEIGHT = 0.15
MODEL_REQUIREMENTS = ["scikit-learn", "lightgbm", "numpy"]  # skips slow dependency inference
# our own model classes, listed so MLflow's safe (skops) format can load them back
TRUSTED_TYPES = [
    "collections.OrderedDict",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMClassifier",
    "sklearn.calibration._CalibratedClassifier",
]
MODELS = ("majority", "logreg", "lgbm")


def _proba_frame(df: pl.DataFrame, proba: np.ndarray) -> pl.DataFrame:
    return df.select(*INCIDENT_KEY, "label").with_columns(
        pl.Series("p_TP", proba[:, 0]),
        pl.Series("p_BP", proba[:, 1]),
        pl.Series("p_FP", proba[:, 2]),
        pl.Series("pred", np.asarray(LABELS)[proba.argmax(1)]),
    )


def _save_preprocessing(
    folder: Path, vocabs: dict, cols: list[str], encoders: dict, threshold: float
) -> None:
    """Everything needed to score a new incident the same way: vocabularies, encoders, columns."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "vocabs.json").write_text(json.dumps(vocabs, indent=2))
    (folder / "feature_columns.json").write_text(json.dumps(cols, indent=2))
    (folder / "router_threshold.json").write_text(json.dumps({"threshold": threshold}))
    for col, enc in encoders.items():
        (folder / f"encoder_{col}.json").write_text(
            json.dumps({"prior": enc["prior"], "table": by_value(enc["table"], col)})
        )


def _start_mlflow(uri: str | None, artifact_dir: Path | None, name: str = "triagecrew-phase1") -> None:
    mlflow.set_tracking_uri(uri or "sqlite:///mlflow.db")
    if mlflow.get_experiment_by_name(name) is None:
        art = (artifact_dir or Path("mlartifacts")).resolve()
        mlflow.create_experiment(name, artifact_location=art.as_uri())
    mlflow.set_experiment(name)


def train_recipe(
    feats: pl.DataFrame, sample_weight: dict[tuple[str, str], float] | None = None
) -> tuple[dict, dict, np.ndarray, pl.DataFrame]:
    """Split, encode and train: (models, encoders, the weights of the training incidents, the validation split encoded)."""
    train, valid = split_train_valid(feats)
    copies = as_new_customers(train, ENCODED)
    encoders = {}
    for col in ENCODED:
        encoders[col] = fit_target_encoder(train, col)
        train, valid = oof_target_encode(train, col), apply_target_encoder(valid, col, encoders[col])
    keys = zip(train["OrgId"].cast(pl.String), train["IncidentId"].cast(pl.String))
    weights = np.array([(sample_weight or {}).get(k, 1.0) for k in keys])
    models = train_models(pl.concat([train, copies]), valid,
                          np.append(weights, np.full(copies.height, NEW_CUSTOMER_WEIGHT)))
    return models | {"new_customer_copies": copies.height}, encoders, weights, valid


def run(
    train_path: Path,
    test_path: Path,
    out: Path,
    mlflow_uri: str | None = None,
    artifact_dir: Path | None = None,
    experiment: str = "triagecrew-phase1",
    sample_weight: dict[tuple[str, str], float] | None = None,
) -> dict:
    """`sample_weight`: (OrgId, IncidentId) -> weight for some training incidents (the rest weigh 1)."""
    out.mkdir(parents=True, exist_ok=True)
    ev_train = pl.scan_parquet(train_path)
    checks = {"train": check_evidence(ev_train), "test": check_evidence(pl.scan_parquet(test_path))}
    vocabs = fit_vocabs(ev_train)
    feats, rep_train = build_incident_features(ev_train, vocabs)
    test, rep_test = build_incident_features(pl.scan_parquet(test_path), vocabs)
    test = test.filter(pl.col("label").is_not_null())

    models, encoders, weights, valid = train_recipe(feats, sample_weight)
    for col, enc in encoders.items():
        test = apply_target_encoder(test, col, enc)
    cols = models["features"]
    data = {"valid": feature_matrix(valid, cols), "test": feature_matrix(test, cols)}
    metrics = {
        split: {m: evaluate(y, predict_proba(models[m], X), list(LABELS)) for m in MODELS}
        for split, (X, y) in data.items()
    }
    metrics |= {
        "grid": models["grid"],
        "n_features": len(cols),
        "train_incidents": len(weights),
        "new_customer_copies": models["new_customer_copies"],
        "valid_incidents": valid.height,
        "test_incidents": test.height,
        "train_file": train_path.as_posix(),
        "test_file": test_path.as_posix(),
        "train_file_incidents": rep_train["incidents"],
        "weighted_incidents": int((weights != 1.0).sum()),
    }

    probs = {}
    for split, frame in (("valid", valid), ("test", test)):
        probs[split] = _proba_frame(frame, predict_proba(models["lgbm"], data[split][0]))
        probs[split].write_parquet(out / f"{split}_proba.parquet")

    def _router_args(p: pl.DataFrame):
        return p["p_TP"].to_numpy(), (p["label"] == TP).to_numpy(), (p["pred"] == TP).to_numpy()

    threshold = choose_threshold(
        *_router_args(probs["valid"]),
        max_tp_autoclosed=MAX_TP_AUTOCLOSED,
        confidence=CAP_CONFIDENCE,
    )
    router = {
        "max_tp_autoclosed": MAX_TP_AUTOCLOSED,
        "confidence": CAP_CONFIDENCE,
        "valid": router_report(*_router_args(probs["valid"]), threshold),
        "test": router_report(*_router_args(probs["test"]), threshold),
    }
    (out / "router.json").write_text(json.dumps(router, indent=2))
    X20 = data["test"][0][:20]
    shap20 = top_shap_features(models["lgbm_raw"], X20, cols, k=5)
    examples = [
        {"OrgId": str(o), "IncidentId": str(i), "label": lab, "top_features": s}
        for o, i, lab, s in zip(
            test["OrgId"][:20], test["IncidentId"][:20], test["label"][:20], shap20
        )
    ]

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "data_report.json").write_text(
        json.dumps(
            {
                "train": rep_train,
                "test": rep_test,
                "contract": checks,
                "vocab_sizes": {k: len(v) for k, v in vocabs.items()},
            },
            indent=2,
        )
    )
    (out / "shap_examples.json").write_text(json.dumps(examples, indent=2))
    _save_preprocessing(out / "preprocessing", vocabs, cols, encoders, threshold)

    _start_mlflow(mlflow_uri, artifact_dir, experiment)
    with mlflow.start_run() as active:
        best = max(models["grid"], key=lambda g: g["valid_macro_f1"])
        mlflow.log_params({k: best[k] for k in ("num_leaves", "learning_rate", "best_iteration")})
        mlflow.log_params({"train_file": str(train_path), "n_features": len(cols),
                           "weighted_incidents": metrics["weighted_incidents"]})
        for split in ("valid", "test"):
            for m in MODELS:
                mlflow.log_metric(f"{split}_{m}_macro_f1", metrics[split][m]["macro_f1"])
            mlflow.log_metric(
                f"{split}_lgbm_tp_missed_rate", metrics[split]["lgbm"]["tp_missed_rate"]
            )
            mlflow.log_metric(f"{split}_router_autoclosed_share", router[split]["autoclosed_share"])
        mlflow.log_param("router_threshold", threshold)
        for name in ("lgbm", "lgbm_raw"):
            mlflow.sklearn.log_model(
                models[name],
                name=name,
                pip_requirements=MODEL_REQUIREMENTS,
                skops_trusted_types=TRUSTED_TYPES,
            )
        mlflow.log_artifacts(str(out))
    metrics["mlflow_run_id"] = active.info.run_id
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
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
