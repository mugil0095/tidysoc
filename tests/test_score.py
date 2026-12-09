import numpy as np
import polars as pl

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
