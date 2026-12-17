"""Phase 4 retrain: the Phase 1 pipeline on GUIDE's training sample plus people's labels -> a candidate bundle.

  python scripts/export_labels.py --out data/labels.parquet   # optional: people's labels from the case store
  python -m scripts.retrain --version v3 [--labels data/labels.parquet]   # ~8 min on the 25% sample

The replay feeds GUIDE's test split, so people's labels sit on test incidents: those incidents move into training
with the person's grade, weighted (GUIDE's own files are not changed), and both models are compared on the rest of
the test split. Writes models/<version>/ (a candidate once the worker starts) and results/phase4/<version>/.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import beta

from scripts.drift_reference import write_reference
from scripts.export_model import EXTRA, export
from triagecrew.data.columns import INCIDENT_KEY, LABELS, TP
from triagecrew.model.metrics import evaluate
from triagecrew.model.train import predict_proba
from triagecrew.pipeline import CAP_CONFIDENCE, MAX_TP_AUTOCLOSED, run
from triagecrew.score import load_bundle

STAFF = ("analyst", "approver", "admin")  # only labels from analyst+ count (plan, global constraints)
FIRST_UPLOAD_ORG = 1_000_000  # uploaders' organisations start here (crew/store.py tenant_org)
# a person checked these on purpose, often where the model was wrong; 5 makes a few hundred of them felt among
# ~150k GUIDE incidents. shortcut: a fixed weight; measure it on held-out labels once there are a few hundred.
HUMAN_WEIGHT = 5.0


def prepare(train: Path, test: Path, labels: Path | None, work: Path) -> tuple[Path, Path, dict]:
    """Training and test files with the labelled test incidents moved into training, and what was used."""
    lab = (pl.read_parquet(labels) if labels else
           pl.DataFrame(schema={"OrgId": pl.Int64, "IncidentId": pl.Int64, "IncidentGrade": pl.String,
                                "role": pl.String}))
    guide = lab.filter(pl.col("OrgId") < FIRST_UPLOAD_ORG)  # uploads are a tenant's own data, not training files
    staff = guide.filter(pl.col("role").is_in(STAFF))
    te = pl.scan_parquet(test)
    schema = te.collect_schema()
    keys = staff.select(*(pl.col(k).cast(schema[k]) for k in INCIDENT_KEY), pl.col("IncidentGrade").alias("human"))
    found = te.select(INCIDENT_KEY).unique().join(keys.lazy(), on=INCIDENT_KEY).collect()
    report = {"labels_in_file": lab.height, "used": found.height, "weight": HUMAN_WEIGHT,
              "incidents": sorted(f"{o}:{i}" for o, i in found.select(INCIDENT_KEY).iter_rows()),
              "left_out": {"uploads": lab.height - guide.height, "below_analyst": guide.height - staff.height,
                           "not_in_test_split": staff.height - found.height}}
    if found.height == 0:
        return train, test, report
    work.mkdir(parents=True, exist_ok=True)
    columns = pl.scan_parquet(train).collect_schema().names()
    moved = te.join(found.lazy(), on=INCIDENT_KEY).with_columns(pl.col("human").alias("IncidentGrade")).select(columns)
    pl.concat([pl.scan_parquet(train), moved], how="vertical_relaxed").sink_parquet(work / "train.parquet")
    te.join(found.lazy(), on=INCIDENT_KEY, how="anti").sink_parquet(work / "test.parquet")
    return work / "train.parquet", work / "test.parquet", report


def tp_autoclosed_upper(p_tp: np.ndarray, is_tp: np.ndarray, pred_is_tp: np.ndarray, threshold: float,
                        confidence: float = CAP_CONFIDENCE) -> float:
    """One-sided Clopper-Pearson upper bound on the share of real attacks the router would auto-close."""
    n, k = int(is_tp.sum()), int((is_tp & ~pred_is_tp & (p_tp < threshold)).sum())
    return float(beta.ppf(confidence, k + 1, n - k)) if n else 1.0


def test_metrics(bundle: Path, test: Path) -> dict:
    """A saved bundle's numbers on a test file, so both models are measured on the same incidents."""
    scorer = load_bundle(bundle)
    feats, X = scorer.matrix(pl.scan_parquet(test))
    keep = feats["label"].is_not_null().to_numpy()
    m = evaluate(feats["label"].to_numpy()[keep], predict_proba(scorer.model, X[keep]), list(LABELS))
    return {"version": json.loads((bundle / "model.json").read_text())["version"],
            "test_macro_f1": m["macro_f1"], "test_tp_missed_rate": m["tp_missed_rate"],
            "test_incidents": int(keep.sum())}


def retrain(version: str, train: Path, test: Path, labels: Path | None, production: Path | None,
            models: Path = Path("models"), results: Path = Path("results/phase4"), mlflow_uri: str | None = None,
            artifact_dir: Path | None = None, golden_extra: tuple = EXTRA) -> dict:
    out, bundle = results / version, models / version
    train_p, test_p, used = prepare(train, test, labels, out / "data")
    weights = {tuple(k.split(":")): HUMAN_WEIGHT for k in used["incidents"]}
    run(train_p, test_p, out, mlflow_uri=mlflow_uri, artifact_dir=artifact_dir, experiment="triagecrew-retrain",
        sample_weight=weights)
    db = Path((mlflow_uri or "sqlite:///mlflow.db").removeprefix("sqlite:///"))
    card = export(out, bundle, version, f"Phase 4 retrain {version} ({used['used']} people's labels)", db,
                  golden_extra)
    write_reference(bundle, train_p)

    proba = pl.read_parquet(out / "test_proba.parquet")
    router = card["metrics"]["router"]
    router["tp_autoclosed_upper"] = tp_autoclosed_upper(
        proba["p_TP"].to_numpy(), (proba["label"] == TP).to_numpy(), (proba["pred"] == TP).to_numpy(),
        router["threshold"])
    prod = test_metrics(production, test_p) if production else None
    card |= {"labels": used, "compared_with": prod, "gates": {
        "macro_f1_not_below_production": None if prod is None else
        card["metrics"]["test_macro_f1"] >= prod["test_macro_f1"],
        "router_cap_holds": router["tp_autoclosed_upper"] <= MAX_TP_AUTOCLOSED,
        "golden_and_lock": all((bundle / f).exists() for f in ("golden.json", "requirements-lock.txt"))}}
    for path in (bundle / "model.json", out / "candidate_metrics.json"):
        path.write_text(json.dumps(card, indent=2))
    return card


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--labels", type=Path, help="from scripts/export_labels.py; none: GUIDE's labels only")
    ap.add_argument("--train", type=Path, default=Path("data/processed/train_sample25.parquet"))
    ap.add_argument("--test", type=Path, default=Path("data/processed/test.parquet"))
    ap.add_argument("--production", type=Path, default=Path("models/phase1"))
    a = ap.parse_args()
    card = retrain(a.version, a.train, a.test, a.labels, a.production)
    print(json.dumps({k: card[k] for k in ("labels", "compared_with", "gates")} | {"metrics": card["metrics"]},
                     indent=2))
