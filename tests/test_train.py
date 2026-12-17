import numpy as np
import polars as pl

from triagecrew.data.columns import BP, FP, LABELS, TP
from triagecrew.model.explain import top_shap_features
from triagecrew.model.metrics import evaluate
from triagecrew.model.train import feature_matrix, predict_proba, split_train_valid, train_models


def _features(n=600, seed=0):
    rng = np.random.default_rng(seed)
    signal = rng.integers(0, 3, n)
    labels = [[TP, BP, FP][s] for s in signal]
    labels[0] = None  # one unlabelled incident
    return pl.DataFrame(
        {
            "OrgId": rng.integers(0, 5, n).astype(str),
            "IncidentId": np.arange(n).astype(str),
            "top_detector": rng.integers(0, 9, n).astype(str),
            "label": labels,
            "signal": signal.astype(float) + rng.normal(0, 0.1, n),
            "noise_a": rng.normal(0, 1, n),
            "noise_b": rng.normal(0, 1, n),
        }
    )


def test_split_drops_null_labels_and_keeps_all_classes():
    train, valid = split_train_valid(_features())
    assert train["label"].null_count() == 0 and valid["label"].null_count() == 0
    assert set(train["label"]) == set(LABELS) == set(valid["label"])
    assert train.height + valid.height == 599


def test_lgbm_beats_majority():
    train, valid = split_train_valid(_features())
    models = train_models(train, valid)
    X, y = feature_matrix(valid, models["features"])
    f1 = {k: evaluate(y, predict_proba(models[k], X), list(LABELS))["macro_f1"]
          for k in ("majority", "logreg", "lgbm")}
    assert f1["lgbm"] > f1["majority"]
    assert f1["lgbm"] > 0.9


def test_top_shap_features_rank_the_signal_first():
    train, valid = split_train_valid(_features())
    models = train_models(train, valid)
    X, _ = feature_matrix(valid, models["features"])
    top = top_shap_features(models["lgbm_raw"], X, models["features"], k=2)
    assert all(len(row) == 2 for row in top)
    assert np.mean([row[0][0] == "signal" for row in top]) > 0.8


def test_sample_weights_reach_the_model():
    train, valid = split_train_valid(_features())
    is_bp = (train["label"] == BP).to_numpy()
    X, y = feature_matrix(valid, train_models(train, valid)["features"])

    def bp_recall(models):
        return float((models["lgbm_raw"].predict(X)[y == BP] == BP).mean())
    assert bp_recall(train_models(train, valid)) > 0.9
    assert bp_recall(train_models(train, valid, weights=np.where(is_bp, 0.0, 1.0))) < 0.1  # weight 0: never learnt
