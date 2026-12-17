"""Baselines, LightGBM with a small grid, isotonic calibration on the validation split."""

import itertools

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from triagecrew.data.columns import INCIDENT_KEY, LABELS
from triagecrew.model.metrics import evaluate

NON_FEATURES = {*INCIDENT_KEY, "label", "top_detector"}
GRID = {"num_leaves": [31, 63], "learning_rate": [0.05, 0.1]}


def feature_columns(df: pl.DataFrame) -> list[str]:
    return [c for c, t in df.schema.items() if c not in NON_FEATURES and t.is_numeric()]


def feature_matrix(df: pl.DataFrame, columns: list[str]) -> tuple[np.ndarray, np.ndarray]:
    return df.select(columns).cast(pl.Float64).to_numpy(), df["label"].to_numpy()


def predict_proba(model, X: np.ndarray) -> np.ndarray:
    """Probabilities with columns in LABELS order, whatever the model's class order."""
    proba = model.predict_proba(X)
    idx = [list(model.classes_).index(c) for c in LABELS]
    return proba[:, idx]


def split_train_valid(
    features: pl.DataFrame, valid_fraction: float = 0.15, seed: int = 42
) -> tuple[pl.DataFrame, pl.DataFrame]:
    labelled = features.filter(pl.col("label").is_not_null())
    idx = np.arange(labelled.height)
    tr, va = train_test_split(
        idx, test_size=valid_fraction, random_state=seed, stratify=labelled["label"].to_numpy()
    )
    return labelled[tr], labelled[va]


def train_models(train: pl.DataFrame, valid: pl.DataFrame, weights: np.ndarray | None = None) -> dict:
    """`weights`: one per training row (people's labels count more); validation stays unweighted."""
    cols = feature_columns(train)
    Xt, yt = feature_matrix(train, cols)
    Xv, yv = feature_matrix(valid, cols)
    models = {
        "features": cols,
        "majority": DummyClassifier(strategy="most_frequent").fit(Xt, yt),
        "logreg": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")
        ).fit(Xt, yt, logisticregression__sample_weight=weights),
    }
    best, best_f1, grid_log = None, -1.0, []
    for leaves, lr in itertools.product(GRID["num_leaves"], GRID["learning_rate"]):
        m = lgb.LGBMClassifier(
            objective="multiclass", n_estimators=1000, num_leaves=leaves, learning_rate=lr,
            class_weight="balanced", random_state=42, verbose=-1,
        )
        # shortcut: deprecated eval_set kept because eval_y does not label-encode string classes
        # in this LightGBM version; switch when it does.
        m.fit(Xt, yt, sample_weight=weights, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(50, verbose=False)])
        f1 = evaluate(yv, predict_proba(m, Xv), list(LABELS))["macro_f1"]
        grid_log.append({"num_leaves": leaves, "learning_rate": lr, "valid_macro_f1": f1,
                         "best_iteration": int(m.best_iteration_ or 0)})
        if f1 > best_f1:
            best, best_f1 = m, f1
    models["lgbm_raw"] = best
    models["lgbm"] = CalibratedClassifierCV(FrozenEstimator(best), method="isotonic").fit(Xv, yv)
    models["grid"] = grid_log
    return models
