import json

import numpy as np

from triagecrew.data.columns import BP, FP, TP
from triagecrew.pipeline import run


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
    assert 0.0 <= router["test"]["tp_autoclosed_rate"] <= 1.0
