import numpy as np
import polars as pl
import pytest

from tests.test_pipeline import _evidence_rows
from triagecrew.pipeline import run
from triagecrew.score import load_scorer


def test_saved_model_reproduces_pipeline_scores(make_evidence, tmp_path):
    train, test = tmp_path / "train.parquet", tmp_path / "test.parquet"
    make_evidence(_evidence_rows(450, 0)).write_parquet(train)
    make_evidence(_evidence_rows(150, 1)).write_parquet(test)
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    out = tmp_path / "out"
    metrics = run(train, test, out, mlflow_uri=uri, artifact_dir=tmp_path / "art")

    scorer = load_scorer(out, metrics["mlflow_run_id"], uri)
    scored = scorer.score(pl.scan_parquet(test))
    assert {"p_TP", "pred", "route", "top_features"} <= set(scored.columns)
    assert set(scored["route"]) <= {"fast_path", "crew"}

    ref = pl.read_parquet(out / "test_proba.parquet")
    both = ref.join(scored, on=["OrgId", "IncidentId"], suffix="_live")
    assert both.height == ref.height
    assert np.allclose(both["p_TP"].to_numpy(), both["p_TP_live"].to_numpy(), atol=1e-9)
    assert (both["pred"] == both["pred_live"]).all()


class ByDetector:  # stands in for the model: an incident's main detector decides. 1 = a real attack, the rest are noise
    classes_ = np.array(["TruePositive", "BenignPositive", "FalsePositive"])

    def predict_proba(self, X):
        return np.array([[0.9, 0.05, 0.05] if attack else [0.001, 0.499, 0.5] for attack in X[:, 0]])


def test_noisy_alerts_cannot_hide_a_real_attack_from_the_agents(make_evidence):
    from triagecrew.score import Scorer

    def rows(incident, detector, n):
        return [{"OrgId": "1", "IncidentId": incident, "AlertId": f"{incident}-{detector}-{i}", "DetectorId": detector,
                 "Timestamp": "2024-06-04T06:05:15.000Z"} for i in range(n)]
    names = [f"te_top_detector_{s}" for s in ("TP", "BP", "FP")]
    scorer = Scorer(vocabs={"Category": [], "EntityType": [], "SuspicionLevel": [], "LastVerdict": [], "mitre": []},
                    columns=names[:1], threshold=0.5, model=ByDetector(), raw_model=None,
                    encoders={"top_detector": {"prior": {"TruePositive": 0, "BenignPositive": 0, "FalsePositive": 1},
                                               "table": {"1": dict(zip(names, (1.0, 0.0, 0.0)))}}})
    ev = make_evidence(rows("10", "1", 1) + rows("10", "2", 5)      # an attack under five noisy alerts
                       + rows("11", "2", 2) + rows("11", "3", 2)    # two kinds of noise
                       + rows("12", "2", 1) + rows("13", "1", 1)).lazy()
    feats, X = scorer.matrix(ev)
    proba = scorer.model.predict_proba(X)
    assert dict(zip(feats["IncidentId"], proba[:, 0]))["10"] < 0.5  # as a whole it looks harmless
    assert dict(zip(feats["IncidentId"], scorer.routes(ev, feats, proba))) == {
        "10": "crew", "11": "fast_path", "12": "fast_path", "13": "crew"}


def test_shipped_bundles_are_registered_once_and_the_bootstrap_becomes_production(tmp_path):
    import json

    from triagecrew.crew.store import CaseStore
    from triagecrew.score import register_bundles

    for folder, version in (("phase1", "v1"), ("v2", "v2")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "model.json").write_text(json.dumps({"version": version, "metrics": {"f1": 0.9}}))
    (tmp_path / "notes").mkdir()  # no model.json: not a bundle
    s = CaseStore(tmp_path / "c.db")
    for _ in range(2):  # every start registers again: nothing changes
        register_bundles(s, tmp_path, bootstrap=tmp_path / "phase1")
    assert {m["version"]: (m["stage"], m["path"]) for m in s.models()} == {
        "v1": ("production", (tmp_path / "phase1").as_posix()), "v2": ("candidate", (tmp_path / "v2").as_posix())}
    s.set_production("v2", "root")
    register_bundles(s, tmp_path, bootstrap=tmp_path / "phase1")  # the bootstrap only fills an empty registry
    assert s.production()["version"] == "v2"
    (tmp_path / "copy").mkdir()
    (tmp_path / "copy" / "model.json").write_text(json.dumps({"version": "v2", "metrics": {}}))
    with pytest.raises(ValueError, match="v2"):  # two folders claiming one version
        register_bundles(s, tmp_path, bootstrap=tmp_path / "phase1")


def test_model_info_returns_the_features_only_when_asked(tmp_path, monkeypatch):
    import triagecrew.crew.cli as cli
    import triagecrew.ingest as ingest
    import triagecrew.score as score

    class Scorer:  # stands in for the saved model: the contract under test is _model_info's
        def score(self, lf, shap_k=3, features=False):
            row = {"p_TP": 0.9, "p_BP": 0.05, "p_FP": 0.05, "pred": "TruePositive", "top_features": ["x (+1.00)"],
                   "route": "crew"}
            return pl.DataFrame([row | ({"features": [1.0, 2.0]} if features else {})])
    pl.DataFrame({"OrgId": [1], "IncidentId": [2]}).write_parquet(tmp_path / "evidence_live.parquet")
    monkeypatch.setattr(cli, "PROCESSED", tmp_path)
    monkeypatch.setattr(ingest, "UPLOADS", tmp_path / "uploads")
    monkeypatch.setattr(score, "load_bundle", lambda bundle: Scorer())
    info = cli._model_info(tmp_path)
    assert info(("1", "2"), features=True)["features"] == [1.0, 2.0]  # the worker stores these for drift
    assert "features" not in info(("1", "2"))  # the crew's evidence pack gets no feature vector
