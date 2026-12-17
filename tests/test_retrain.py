import json

import polars as pl

from scripts.retrain import prepare, retrain
from tests.test_pipeline import _evidence_rows
from triagecrew.data.columns import BP, TP


def _labels(path, rows):
    pl.DataFrame(rows, schema={"OrgId": pl.Int64, "IncidentId": pl.Int64, "IncidentGrade": pl.String,
                               "role": pl.String}, orient="row").write_parquet(path)
    return path


def test_labelled_test_incidents_move_into_training_with_the_persons_grade(make_evidence, tmp_path):
    train, test = tmp_path / "train.parquet", tmp_path / "test.parquet"
    make_evidence(_evidence_rows(30, 0)).write_parquet(train)
    org = 7  # one organisation, so each incident is one key; GUIDE's train and test keys never overlap
    make_evidence([r | {"OrgId": org, "IncidentId": r["IncidentId"] + 1000} for r in _evidence_rows(9, 1)]
                  ).write_parquet(test)  # incident 1000 is a TruePositive in GUIDE
    labels = _labels(tmp_path / "labels.parquet", [
        (org, 1000, BP, "analyst"),           # used: moves into training as BenignPositive
        (1_000_000, 5, TP, "admin"),          # an upload: a tenant's own data, not in the training files
        (org, 1001, TP, "viewer"),            # below analyst: does not count
        (org, 99999, TP, "approver")])        # not in the test split
    tr, te, report = prepare(train, test, labels, tmp_path / "work")

    assert report == {"labels_in_file": 4, "used": 1, "weight": 5.0, "incidents": ["7:1000"],
                      "left_out": {"uploads": 1, "below_analyst": 1, "not_in_test_split": 1}}
    moved = pl.read_parquet(tr).filter(pl.col("IncidentId") == "1000")
    assert moved.height > 0 and set(moved["IncidentGrade"]) == {BP}
    assert pl.read_parquet(te).filter(pl.col("IncidentId") == "1000").height == 0  # held out of both models' test
    assert pl.read_parquet(te).height == pl.read_parquet(test).height - moved.height
    assert pl.read_parquet(test).filter(pl.col("IncidentId") == "1000")["IncidentGrade"][0] == TP  # GUIDE's own kept


def test_the_router_cap_is_checked_at_95_percent_confidence():
    import numpy as np

    from scripts.retrain import tp_autoclosed_upper

    is_tp = np.r_[np.ones(1000, bool), np.zeros(1000, bool)]
    p_tp = np.r_[np.full(1000, 0.9), np.full(1000, 0.001)]
    pred_is_tp = p_tp > 0.5
    assert abs(tp_autoclosed_upper(p_tp, is_tp, pred_is_tp, 0.01) - (1 - 0.05 ** (1 / 1000))) < 1e-9  # none closed
    p_tp[:5], pred_is_tp[:5] = 0.001, False  # 5 of 1000 attacks closed: 0.5%, but the bound at 95% is above 1%
    assert tp_autoclosed_upper(p_tp, is_tp, pred_is_tp, 0.01) > 0.01


def test_no_labels_trains_on_the_files_as_they_are(make_evidence, tmp_path):
    train, test = tmp_path / "train.parquet", tmp_path / "test.parquet"
    make_evidence(_evidence_rows(30, 0)).write_parquet(train)
    make_evidence(_evidence_rows(9, 1)).write_parquet(test)
    assert prepare(train, test, None, tmp_path / "work") == (
        train, test, {"labels_in_file": 0, "used": 0, "weight": 5.0, "incidents": [],
                      "left_out": {"uploads": 0, "below_analyst": 0, "not_in_test_split": 0}})


def test_retrain_writes_a_bundle_the_worker_loads_as_a_candidate(make_evidence, tmp_path, monkeypatch):
    import triagecrew.crew.cli as cli
    import triagecrew.ingest as ingest
    from triagecrew.crew.store import CaseStore
    from triagecrew.score import register_bundles
    from triagecrew.worker import load_model

    train, test = tmp_path / "train.parquet", tmp_path / "test.parquet"
    make_evidence(_evidence_rows(450, 0)).write_parquet(train)
    make_evidence(_evidence_rows(150, 1)).write_parquet(test)
    monkeypatch.setattr(cli, "PROCESSED", tmp_path / "processed")  # the golden incidents come from the live file
    monkeypatch.setattr(ingest, "UPLOADS", tmp_path / "uploads")
    (tmp_path / "processed").mkdir()
    make_evidence(_evidence_rows(150, 1)).write_parquet(tmp_path / "processed" / "evidence_live.parquet")
    uri, models = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}", tmp_path / "models"

    kw = dict(train=train, test=test, labels=None, models=models, results=tmp_path / "results", mlflow_uri=uri,
              artifact_dir=tmp_path / "art", golden_extra=())
    v1 = retrain("v1", production=None, **kw)  # the first bundle has nothing to compare with
    assert v1["compared_with"] is None and v1["gates"]["macro_f1_not_below_production"] is None
    v2 = retrain("v2", production=models / "v1", **kw)

    card = json.loads((models / "v2" / "model.json").read_text())
    assert card == v2 == json.loads((tmp_path / "results" / "v2" / "candidate_metrics.json").read_text())
    assert card["version"] == "v2" and card["labels"]["used"] == 0
    # same data, same seed: production scored on the same test incidents matches the candidate exactly
    assert card["compared_with"]["version"] == "v1"
    assert card["compared_with"]["test_macro_f1"] == card["metrics"]["test_macro_f1"]
    upper = card["metrics"]["router"]["tp_autoclosed_upper"]
    assert card["gates"] == {"macro_f1_not_below_production": True, "router_cap_holds": upper <= 0.01,
                             "golden_and_lock": True}  # ~50 attacks cannot prove 1%: the real split has ~100k
    for f in ("golden.json", "requirements-lock.txt", "drift_reference.json", "SOURCE.txt", "lgbm", "lgbm_raw"):
        assert (models / "v2" / f).exists(), f
    load_model(models / "v2")  # loads and passes its own golden check, as the worker does
    assert "file:" not in (models / "v2" / "lgbm" / "MLmodel").read_text()  # no folder of this machine

    cases = CaseStore(tmp_path / "c.db")
    register_bundles(cases, models, bootstrap=models / "v1")
    assert {m["version"]: m["stage"] for m in cases.models()} == {"v1": "production", "v2": "candidate"}
