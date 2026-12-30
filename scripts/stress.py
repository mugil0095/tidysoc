"""Where the models break, measured on the test split: every shipped model side by side.

  python -m scripts.stress      # about 20 min -> results/phase4/stress.json, then scripts/write_results.py

- noise: alerts of a detector that is usually a false alarm, added to real attacks so that the router closes them
- by_organisation: whether the router's 1% limit also holds inside single organisations
- shared_alerts: whether test incidents that share an alert with a training incident flatter the score
- later_days: GUIDE's two files cover the same weeks; the same recipe when it may only learn from earlier days, and what its
  threshold closes then (on all the training data: a model from the 25% sample closes less and hides the problem)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from scripts.new_customer import train_scorer
from triagecrew.data.columns import INCIDENT_KEY, LABELS, TP, TS_FORMAT
from triagecrew.model.metrics import evaluate
from triagecrew.model.train import predict_proba
from triagecrew.router.threshold import route
from triagecrew.score import Scorer, load_bundle

ATTACKS, NOISE, CUT = 2000, (5, 50), pl.datetime(2024, 6, 8)
MANY = 20  # real attacks an organisation needs before its own share says anything


def closed(scorer: Scorer, evidence: pl.LazyFrame) -> tuple[pl.DataFrame, np.ndarray]:
    """Per incident: closed by the threshold alone, and by the rule in use (Scorer.routes)."""
    feats, X = scorer.matrix(evidence)
    proba = predict_proba(scorer.model, X)
    alone = [route(p, LABELS[i], scorer.threshold) == "fast_path" for p, i in zip(proba[:, 0], proba.argmax(1))]
    return feats.select(*INCIDENT_KEY, "label").with_columns(
        threshold_only=pl.Series(alone), in_use=pl.Series([r == "fast_path" for r in scorer.routes(evidence, feats, proba)])
    ), proba


def with_noise(base: pl.DataFrame, n: int, detector: int) -> pl.DataFrame:
    """`n` harmless-looking alerts of `detector` added to every incident, at the time of its first row."""
    first = base.group_by(INCIDENT_KEY, maintain_order=True).first().select(base.columns).with_columns(
        DetectorId=pl.lit(detector, base.schema["DetectorId"]), MitreTechniques=pl.lit(None, pl.String),
        EntityType=pl.lit("Ip"), LastVerdict=pl.lit("NoThreatsFound"), SuspicionLevel=pl.lit(None, pl.String))
    return pl.concat([base, *(first.with_columns(pl.col("AlertId") + 10**9 + i) for i in range(n))])


def model_report(scorer: Scorer, test: pl.LazyFrame, shared: pl.DataFrame) -> tuple[dict, pl.DataFrame]:
    df, proba = closed(scorer, test)
    attacks = df.filter(pl.col("label") == TP)
    orgs = attacks.group_by("OrgId").agg(pl.len().alias("attacks"), pl.col("in_use").sum().alias("closed")).filter(
        pl.col("attacks") >= MANY).with_columns(share=pl.col("closed") / pl.col("attacks")).sort("share", descending=True)
    twin = df.join(shared.with_columns(twin=True), on=INCIDENT_KEY, how="left", maintain_order="left")[
        "twin"].fill_null(False).to_numpy()
    y = df["label"].to_numpy()
    return {"closed": {k: round(df[k].mean(), 4) for k in ("threshold_only", "in_use")},
            "attacks": attacks.height,
            "attacks_closed": {k: int(attacks[k].sum()) for k in ("threshold_only", "in_use")},
            "by_organisation": {"organisations": orgs.height, "above_10_percent": orgs.filter(pl.col("share") > .1).height,
                                "most": orgs.sort("closed", descending=True).select("attacks", "closed").row(0, named=True)},
            "shared_alerts": {name: {"incidents": int(m.sum()),
                                     "macro_f1": round(evaluate(y[m], proba[m], list(LABELS))["macro_f1"], 4)}
                              for name, m in (("sharing", twin), ("not_sharing", ~twin))}}, df


def graded(f: pl.LazyFrame) -> pl.DataFrame:
    """When each incident with a grade began and ended."""
    ts = pl.col("Timestamp").cast(pl.String).str.to_datetime(TS_FORMAT, strict=False)
    return f.filter(pl.col("IncidentGrade").is_not_null()).group_by(INCIDENT_KEY).agg(
        first=ts.min(), last=ts.max()).sort(INCIDENT_KEY).collect()  # the sample in later_days() goes by position


def later_days(train: pl.LazyFrame, test: pl.LazyFrame) -> dict:
    """Two models of one recipe and size, tested on the same later incidents: one knows only earlier days."""
    known, later = graded(train), graded(test).filter(pl.col("first") >= CUT)
    past = known.filter(pl.col("last") < CUT)
    out = {"train_incidents": past.height, "test_incidents": later.height}
    for name, keys in (("earlier_days", past), ("all_days", known.sample(past.height, seed=1))):
        scorer = train_scorer(train.join(keys.lazy().select(INCIDENT_KEY), on=INCIDENT_KEY))
        df, proba = closed(scorer, test.join(later.lazy().select(INCIDENT_KEY), on=INCIDENT_KEY))
        m = evaluate(df["label"].to_numpy(), proba, list(LABELS))
        out[name] = {"macro_f1": round(m["macro_f1"], 4), "tp_missed_rate": round(m["tp_missed_rate"], 4),
                     "closed": round(df["in_use"].mean(), 4),
                     "attacks_closed": round(df.filter(pl.col("label") == TP)["in_use"].mean(), 4)}
    return out


def main(data: Path, bundles: list[Path], out: Path) -> dict:
    test, train = pl.scan_parquet(data / "test.parquet"), pl.scan_parquet(data / "train.parquet")
    alerts = ["OrgId", "AlertId"]
    shared = test.select(*INCIDENT_KEY, "AlertId").unique().join(
        train.select(alerts).unique(), on=alerts).select(INCIDENT_KEY).unique().collect()
    scorers = {json.loads((folder / "model.json").read_text())["version"]: load_bundle(folder) for folder in bundles}
    models, open_attacks = {}, None  # the real attacks that every model sends to the agents today
    for name, scorer in scorers.items():
        models[name], df = model_report(scorer, test, shared)
        found = df.filter((pl.col("label") == TP) & ~pl.col("threshold_only")).select(INCIDENT_KEY)
        open_attacks = found if open_attacks is None else open_attacks.join(found, on=INCIDENT_KEY)
    pick = open_attacks.sort(INCIDENT_KEY).sample(ATTACKS, seed=7)
    base = test.join(pick.lazy(), on=INCIDENT_KEY).collect()
    for name, scorer in scorers.items():
        table = scorer.encoders["top_detector"]["table"]
        noisy = int(max(table, key=lambda d: table[d]["te_top_detector_FP"]))
        models[name]["noise"] = {str(n): {k: round(df[k].mean(), 4) for k in ("threshold_only", "in_use")}
                                 for n in NOISE for df in [closed(scorer, with_noise(base, n, noisy).lazy())[0]]}
    report = {"models": models, "noise_attacks": ATTACKS, "later_days": later_days(train, test)}
    out.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--models", type=Path, nargs="+", default=[Path("models/phase1"), Path("models/v3"), Path("models/v4")])
    ap.add_argument("--out", type=Path, default=Path("results/phase4/stress.json"))
    a = ap.parse_args()
    print(json.dumps(main(a.data, a.models, a.out), indent=2))
