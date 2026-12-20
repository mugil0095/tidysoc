"""Where the models break, measured on the test split: production and the candidate side by side.

  python -m scripts.stress      # about 5 min -> results/phase4/stress.json, then scripts/write_results.py

- noise: alerts of a detector that is usually a false alarm, added to real attacks so that the router closes them
- by_organisation: whether the router's 1% limit also holds inside single organisations
- shared_alerts: whether test incidents that share an alert with a training incident flatter the score
- later_days: GUIDE's two files cover the same weeks; the same recipe when it may only learn from earlier days
"""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from triagecrew.data.columns import INCIDENT_KEY, LABELS, TP, TS_FORMAT
from triagecrew.features.encoding import apply_target_encoder, fit_target_encoder, oof_target_encode
from triagecrew.features.incident import build_incident_features, fit_vocabs
from triagecrew.model.metrics import evaluate
from triagecrew.model.train import feature_columns, feature_matrix, predict_proba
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


def later_days(train: pl.LazyFrame, test: pl.LazyFrame) -> dict:
    """Two models of one recipe and size, tested on the same later incidents: one knows only earlier days."""
    ts = pl.col("Timestamp").cast(pl.String).str.to_datetime(TS_FORMAT, strict=False)

    def features(f: pl.LazyFrame) -> pl.DataFrame:
        span = f.group_by(INCIDENT_KEY).agg(ts.min().alias("_first"), ts.max().alias("_last")).collect()
        return build_incident_features(f, vocabs)[0].filter(pl.col("label").is_not_null()).join(
            span, on=INCIDENT_KEY).sort(INCIDENT_KEY)  # folds and samples go by position

    vocabs = fit_vocabs(train)
    known = features(train)
    later = features(test).filter(pl.col("_first") >= CUT).drop("_first", "_last")
    past = known.filter(pl.col("_last") < CUT).drop("_first", "_last")
    out = {"train_incidents": past.height, "test_incidents": later.height}
    for name, tr in (("earlier_days", past), ("all_days", known.drop("_first", "_last").sample(past.height, seed=1))):
        te = later
        for col in ("OrgId", "top_detector"):
            enc = fit_target_encoder(tr, col)
            tr, te = oof_target_encode(tr, col), apply_target_encoder(te, col, enc)
        cols = feature_columns(tr)
        model = lgb.LGBMClassifier(objective="multiclass", n_estimators=300, num_leaves=63, learning_rate=0.05,
                                   class_weight="balanced", random_state=42, verbose=-1).fit(*feature_matrix(tr, cols))
        X, y = feature_matrix(te, cols)
        m = evaluate(y, predict_proba(model, X), list(LABELS))
        out[name] = {"macro_f1": round(m["macro_f1"], 4), "tp_missed_rate": round(m["tp_missed_rate"], 4)}
    return out


def main(data: Path, bundles: dict[str, Path], out: Path) -> dict:
    test, train = pl.scan_parquet(data / "test.parquet"), pl.scan_parquet(data / "train.parquet")
    alerts = ["OrgId", "AlertId"]
    shared = test.select(*INCIDENT_KEY, "AlertId").unique().join(
        train.select(alerts).unique(), on=alerts).select(INCIDENT_KEY).unique().collect()
    scorers = {name: load_bundle(folder) for name, folder in bundles.items()}
    models, frames = {}, []
    for name, scorer in scorers.items():
        models[name], df = model_report(scorer, test, shared)
        frames.append(df.filter((pl.col("label") == TP) & ~pl.col("threshold_only")).select(INCIDENT_KEY))
    # real attacks that every model sends to the agents today
    pick = frames[0].join(frames[1], on=INCIDENT_KEY).sort(INCIDENT_KEY).sample(ATTACKS, seed=7)
    base = test.join(pick.lazy(), on=INCIDENT_KEY).collect()
    for name, scorer in scorers.items():
        table = scorer.encoders["top_detector"]["table"]
        noisy = int(max(table, key=lambda d: table[d]["te_top_detector_FP"]))
        models[name]["noise"] = {str(n): {k: round(df[k].mean(), 4) for k in ("threshold_only", "in_use")}
                                 for n in NOISE for df in [closed(scorer, with_noise(base, n, noisy).lazy())[0]]}
    report = {"models": models, "noise_attacks": ATTACKS,
              "later_days": later_days(pl.scan_parquet(data / "train_sample25.parquet"), test)}
    out.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--production", type=Path, default=Path("models/phase1"))
    ap.add_argument("--candidate", type=Path, default=Path("models/v3"))
    ap.add_argument("--out", type=Path, default=Path("results/phase4/stress.json"))
    a = ap.parse_args()
    print(json.dumps(main(a.data, {"production": a.production, "candidate": a.candidate}, a.out), indent=2))
