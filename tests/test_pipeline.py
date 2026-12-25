import json

import numpy as np
import polars as pl
import pytest

from triagecrew.data.columns import BP, FP, TP
from triagecrew.pipeline import NEW_CUSTOMER_WEIGHT, run


def _evidence_rows(n_incidents, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for inc in range(n_incidents):
        grade = [TP, BP, FP][inc % 3]
        cat = {TP: "InitialAccess", BP: "Discovery", FP: "Exfiltration"}[grade]
        for a in range(int(rng.integers(1, 4))):
            rows.append({"Id": f"{inc}-{a}", "OrgId": int(rng.integers(0, 4)), "IncidentId": inc,
                         "AlertId": f"{inc}-{a}", "DetectorId": int(rng.integers(0, 6)),
                         "Timestamp": "2024-06-04T06:00:00.000Z", "IncidentGrade": grade,
                         "Category": cat, "EntityType": "User", "MitreTechniques": "T1078"})
    return rows


def test_pipeline_writes_all_outputs(make_evidence, tmp_path):
    train, test = tmp_path / "train.parquet", tmp_path / "test.parquet"
    make_evidence(_evidence_rows(450, 0)).write_parquet(train)
    make_evidence(_evidence_rows(150, 1)).write_parquet(test)
    out = tmp_path / "results"
    db = (tmp_path / "mlflow.db").as_posix()
    run(train, test, out, mlflow_uri=f"sqlite:///{db}", artifact_dir=tmp_path / "artifacts")
    metrics = json.loads((out / "metrics.json").read_text())
    assert set(metrics["test"]) == {"majority", "logreg", "lgbm"}
    assert metrics["test"]["lgbm"]["macro_f1"] > 0.9
    for name in ("data_report.json", "shap_examples.json", "valid_proba.parquet",
                 "test_proba.parquet"):
        assert (out / name).exists()
    router = json.loads((out / "router.json").read_text())
    assert router["max_tp_autoclosed"] == 0.01
    assert router["confidence"] == 0.95
    assert 0.0 <= router["test"]["tp_autoclosed_rate"] <= 1.0


def test_pipeline_is_reproducible_and_saves_the_model(make_evidence, tmp_path):
    import mlflow

    train, test = tmp_path / "train.parquet", tmp_path / "test.parquet"
    make_evidence(_evidence_rows(450, 0)).write_parquet(train)
    make_evidence(_evidence_rows(150, 1)).write_parquet(test)
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    a = run(train, test, tmp_path / "a", mlflow_uri=uri, artifact_dir=tmp_path / "art")
    b = run(train, test, tmp_path / "b", mlflow_uri=uri, artifact_dir=tmp_path / "art")
    assert a["test"] == b["test"] and a["valid"] == b["valid"]
    assert json.loads((tmp_path / "a" / "router.json").read_text()) == json.loads(
        (tmp_path / "b" / "router.json").read_text())

    mlflow.set_tracking_uri(uri)
    model = mlflow.sklearn.load_model(f"runs:/{a['mlflow_run_id']}/lgbm")
    assert set(model.classes_) == {TP, BP, FP}
    for name in ("vocabs.json", "feature_columns.json", "encoder_OrgId.json",
                 "encoder_top_detector.json"):
        assert (tmp_path / "a" / "preprocessing" / name).exists()


def test_pipeline_rejects_unknown_grade(make_evidence, tmp_path):
    rows = _evidence_rows(30, 0)
    rows[0]["IncidentGrade"] = "Maybe"
    train = tmp_path / "train.parquet"
    make_evidence(rows).write_parquet(train)
    with pytest.raises(ValueError, match="unknown IncidentGrade"):
        run(train, train, tmp_path / "out", mlflow_uri=f"sqlite:///{(tmp_path / 'm.db').as_posix()}")


def test_pipeline_weights_the_given_incidents(make_evidence, tmp_path):
    train, test = tmp_path / "train.parquet", tmp_path / "test.parquet"
    rows = _evidence_rows(450, 0)
    make_evidence(rows).write_parquet(train)
    make_evidence(_evidence_rows(150, 1)).write_parquet(test)
    weights = {(str(r["OrgId"]), str(r["IncidentId"])): 5.0 for r in rows}  # every incident: all train rows count
    m = run(train, test, tmp_path / "out", mlflow_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
            artifact_dir=tmp_path / "art", sample_weight=weights)
    assert m["weighted_incidents"] == m["train_incidents"]


def test_training_also_shows_the_model_incidents_as_if_from_new_customers(make_evidence, tmp_path, monkeypatch):
    import triagecrew.pipeline as pipeline

    seen, real = {}, pipeline.train_models

    def spy(train, valid, weights):
        seen.update(train=train, valid=valid, weights=weights)
        return real(train, valid, weights)
    monkeypatch.setattr(pipeline, "train_models", spy)
    train, test = tmp_path / "train.parquet", tmp_path / "test.parquet"
    make_evidence(_evidence_rows(450, 0)).write_parquet(train)
    make_evidence(_evidence_rows(150, 1)).write_parquet(test)
    m = run(train, test, tmp_path / "out", mlflow_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
            artifact_dir=tmp_path / "art")
    copies = seen["weights"] == NEW_CUSTOMER_WEIGHT
    assert set(seen["weights"][~copies]) == {1.0}
    assert (seen["train"]["top_detector"].str.contains("/").to_numpy() == copies).all()  # each weight at its own row
    assert (~copies).sum() == m["train_incidents"] and copies.sum() == m["new_customer_copies"] > 0
    keys = [seen[k].select(pl.struct("OrgId", "IncidentId")).to_series() for k in ("train", "valid")]
    assert not keys[0].is_in(keys[1].implode()).any()  # no copy of a validation incident
