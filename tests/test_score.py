import numpy as np
import polars as pl
import pytest

from tests.test_pipeline import _evidence_rows
from triagecrew.crew.store import FIRST_UPLOAD_ORG
from triagecrew.pipeline import run
from triagecrew.score import load_scorer

NEW = str(FIRST_UPLOAD_ORG)  # an uploader's organisation


def test_saved_model_reproduces_pipeline_scores(make_evidence, tmp_path):
    train, test = tmp_path / "train.parquet", tmp_path / "test.parquet"
    for file, n, seed in ((train, 450, 0), (test, 150, 1)):  # only the organisation tells the grades apart: its history counts
        make_evidence([r | {"OrgId": r["IncidentId"] % 3, "Category": "Discovery"} for r in _evidence_rows(n, seed)]
                      ).write_parquet(file)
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


def test_a_new_organisations_history_is_its_own_grades_and_nothing_else(make_evidence):
    from triagecrew.score import Scorer

    prior = {"TruePositive": 0.4, "BenignPositive": 0.4, "FalsePositive": 0.2}
    trained = {"7": {f"te_top_detector_{c}": v for c, v in (("TP", 0.9), ("BP", 0.05), ("FP", 0.05))}}
    scorer = Scorer(vocabs={"Category": [], "EntityType": [], "SuspicionLevel": [], "LastVerdict": [], "mitre": []},
                    columns=[f"te_{col}_{c}" for col in ("OrgId", "top_detector") for c in ("TP", "BP", "FP")],
                    threshold=0.5, model=None, raw_model=None, encoders={
                        "OrgId": {"prior": prior, "table": {}}, "top_detector": {"prior": prior, "table": trained}})

    def rows(detectors, grade=None):
        return make_evidence([{"OrgId": "1000000", "IncidentId": f"{grade}{i}", "AlertId": "1", "DetectorId": d,
                               "Timestamp": "2024-06-04T06:05:15.000Z", "IncidentGrade": grade}
                              for i, d in enumerate(detectors)]).lazy()
    new, mix = rows(["9", "7"]), list(prior.values())
    graded = pl.concat([rows(["9", "9", "8", "8"], "TruePositive"), rows(["8"], "FalsePositive")])
    # (its own count + 20 * the overall mix) / (its own incidents + 20), as the training data is encoded. Its detector 7
    # only shares a number with the one from training
    assert np.allclose(scorer.with_history(graded).matrix(new)[1],
                       [[12 / 25, 8 / 25, 5 / 25, 10 / 22, 8 / 22, 4 / 22], [12 / 25, 8 / 25, 5 / 25, *mix]])
    assert np.allclose(scorer.with_history(graded.filter(False)).matrix(new)[1], [mix * 2] * 2)
    assert np.allclose(scorer.matrix(new)[1][1], [*mix, 0.9, 0.05, 0.05])  # without a history nothing changes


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


def test_model_info_returns_the_features_and_linked_incidents_only_when_asked(tmp_path, monkeypatch):
    import triagecrew.crew.cli as cli
    import triagecrew.ingest as ingest
    import triagecrew.score as score

    class Scorer:  # stands in for the saved model: the contract under test is _model_info's
        def score(self, lf, shap_k=3, features=False):
            row = {"p_TP": 0.9, "p_BP": 0.05, "p_FP": 0.05, "pred": "TruePositive", "top_features": ["x (+1.00)"],
                   "route": "crew"}
            return pl.DataFrame([row | ({"features": [1.0, 2.0]} if features else {})])
    # incident 2 has alerts 10, 11 and one without a number; 4 has another detector's alert 10, organisation 9 its own
    rows = [(1, 2, 10, 7), (1, 2, 11, 7), (1, 2, None, 7), (1, 3, 11, 7), (1, 3, 10, 7), (1, 4, 10, 8), (1, 5, 12, 7),
            (1, 6, None, 7), (9, 3, 10, 7)]
    pl.DataFrame(rows, orient="row", schema=["OrgId", "IncidentId", "AlertId", "DetectorId"]).write_parquet(
        tmp_path / "evidence_live.parquet")
    monkeypatch.setattr(cli, "PROCESSED", tmp_path)
    monkeypatch.setattr(ingest, "UPLOADS", tmp_path / "uploads")
    monkeypatch.setattr(score, "load_bundle", lambda bundle: Scorer())
    info = cli._model_info(tmp_path)
    asked = info(("1", "2"), features=True)
    assert asked["features"] == [1.0, 2.0] and asked["linked"] == ["1:3"]  # for the worker: drift, and linked cases
    assert not {"features", "linked"} & set(info(("1", "2")))  # the crew's evidence pack gets neither


@pytest.mark.parametrize("pred, attack", [("BenignPositive", {"attack": "1:9", "shared": 2}), ("TruePositive", None)])
def test_model_info_names_the_attack_that_a_harmless_looking_incident_is_most_like(
        make_evidence, tmp_path, monkeypatch, pred, attack):
    import triagecrew.crew.cli as cli
    import triagecrew.ingest as ingest
    import triagecrew.score as score

    class Scorer:
        def with_history(self, graded):
            return self

        def score(self, lf, shap_k=3, features=False):
            row = {"p_TP": 0.1, "p_BP": 0.8, "p_FP": 0.1, "pred": pred, "top_features": [], "route": "fast_path"}
            return pl.DataFrame([row | {"features": [1.0]}])

    def row(org, incident, hour, grade=None):
        return {"OrgId": org, "IncidentId": incident, "AlertId": incident, "Timestamp": f"2024-06-04T{hour:02}:00:00.000Z",
                "IncidentGrade": grade, "AccountUpn": "A", "DeviceId": "D"}
    make_evidence([row(1, 2, 9), row(1, 8, 7), row(NEW, 2, 9), row(NEW, 3, 8)]).write_parquet(tmp_path / "evidence_live.parquet")
    make_evidence([row(1, 9, 8, "TruePositive"), row(1, 7, 7, "BenignPositive"), row(NEW, 4, 8, "TruePositive")]).write_parquet(
        tmp_path / "evidence_history.parquet")
    monkeypatch.setattr(cli, "PROCESSED", tmp_path)
    monkeypatch.setattr(ingest, "UPLOADS", tmp_path / "uploads")
    monkeypatch.setattr(score, "load_bundle", lambda bundle: Scorer())
    info = cli._model_info(tmp_path)
    assert info(("1", "2"), features=True).get("similar_attack") == attack
    assert "similar_attack" not in info(("1", "2"))  # the crew's evidence pack does not get it
    own = attack and {"attack": f"{NEW}:3", "shared": 2}  # at an uploader's organisation only their own grades count
    assert info((NEW, "2"), features=True, grades={"3": "TruePositive"}).get("similar_attack") == own
    assert "similar_attack" not in info((NEW, "2"), features=True, grades={"3": "BenignPositive"})
    assert "similar_attack" not in info((NEW, "2"), features=True, grades={})


def test_an_upload_is_scored_with_its_organisations_grades_and_never_closed_by_the_model(tmp_path, monkeypatch):
    import triagecrew.crew.cli as cli
    import triagecrew.ingest as ingest
    import triagecrew.score as score

    class Scorer:
        def __init__(self, history=None):
            self.history = history

        def with_history(self, graded):
            return Scorer(sorted(graded.select("OrgId", "IncidentId", "IncidentGrade").collect().rows()))

        def score(self, lf, shap_k=3, features=False):
            return pl.DataFrame([{"p_TP": 0.001, "p_BP": 0.9, "p_FP": 0.099, "pred": "BenignPositive", "route": "fast_path",
                                  "top_features": [str(self.history)]}])
    pl.DataFrame({"OrgId": [1, 1000000, 1000000, 1000000, 1000001], "IncidentId": [2, 2, 3, 4, 3], "IncidentGrade": None},
                 schema_overrides={"IncidentGrade": pl.String}).write_parquet(tmp_path / "evidence_live.parquet")
    monkeypatch.setattr(cli, "PROCESSED", tmp_path)
    monkeypatch.setattr(ingest, "UPLOADS", tmp_path / "uploads")
    monkeypatch.setattr(score, "load_bundle", lambda bundle: Scorer())
    info = cli._model_info(tmp_path)
    for grades, history in (({}, []), ({"3": "FalsePositive"}, [(1000000, 3, "FalsePositive")])):
        r = info(("1000000", "2"), grades=grades)
        assert (r["own_grades"], r["route"], r["top_features"]) == (len(grades), "crew", [str(history)])
        assert r["note"].endswith("crew")
    guide = info(("1", "2"))  # the model was trained on it: nothing changes
    assert guide["route"] == "fast_path" and "own_grades" not in guide and guide["top_features"] == ["None"]
