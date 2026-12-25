"""How the model does for a new customer, before and after they grade a few of their own incidents.

v3 has seen nearly every organisation in GUIDE, so its recipe is trained again here without a fifth of them. Those play
the new customers. Each grades a few of its first 50 incidents (one uploaded file) or has graded them all before, with
GUIDE's own grades; the model learns from them the way it does in the app (Scorer.with_history) and is measured on the
organisation's next 100.

  python -m scripts.new_customer      # about 6 min -> results/phase4/new_customer.json, then scripts/write_results.py
"""

import argparse
import json
from pathlib import Path
from zlib import crc32

import polars as pl

from triagecrew.crew.store import LEARN_AT
from triagecrew.data.columns import INCIDENT_KEY, LABELS, TP
from triagecrew.features.encoding import apply_target_encoder, by_value, fit_target_encoder, oof_target_encode
from triagecrew.features.incident import build_incident_features, fit_vocabs
from triagecrew.model.metrics import evaluate
from triagecrew.model.train import feature_matrix, predict_proba, split_train_valid, train_models
from triagecrew.pipeline import CAP_CONFIDENCE, ENCODED, MAX_TP_AUTOCLOSED
from triagecrew.router.threshold import choose_threshold
from triagecrew.score import Scorer

FILE, AFTER = 50, 100  # incidents of each organisation that it grades from, and the ones after them that are measured
PARTS = 8  # GUIDE is read in parts: all of it at once needs more memory than a laptop has


def train_without(train: pl.LazyFrame, new: list[int]) -> Scorer:
    """The pipeline's recipe on every organisation but `new`."""
    train = train.filter(~pl.col("OrgId").is_in(new))
    vocabs = fit_vocabs(train)
    feats = pl.concat([build_incident_features(train.filter(pl.col("OrgId") % PARTS == i), vocabs)[0]
                       for i in range(PARTS)]).sort(INCIDENT_KEY)  # splits and folds go by position
    fit, valid = split_train_valid(feats)
    encoders = {}
    for col in ENCODED:
        enc = fit_target_encoder(fit, col)
        fit, valid = oof_target_encode(fit, col), apply_target_encoder(valid, col, enc)
        encoders[col] = enc | {"table": by_value(enc["table"], col)}
    models = train_models(fit, valid)
    X, y = feature_matrix(valid, models["features"])
    p = predict_proba(models["lgbm"], X)
    threshold = choose_threshold(p[:, 0], y == TP, p.argmax(1) == LABELS.index(TP), MAX_TP_AUTOCLOSED, CAP_CONFIDENCE)
    return Scorer(vocabs, models["features"], encoders, threshold, models["lgbm"], models["lgbm_raw"])


def in_order(evidence: pl.LazyFrame) -> pl.DataFrame:
    """The graded incidents, numbered from 0 within their organisation by the time they started."""
    incidents = evidence.group_by(INCIDENT_KEY).agg(
        pl.col("Timestamp").min(), label=pl.col("IncidentGrade").drop_nulls().mode().sort().first())
    return (incidents.filter(pl.col("label").is_not_null()).sort("OrgId", "Timestamp", "IncidentId").collect()
            .with_columns(nth=pl.int_range(pl.len()).over("OrgId")))


def measure(scorer: Scorer, evidence: pl.LazyFrame) -> dict:
    feats, X = scorer.matrix(evidence)
    p = predict_proba(scorer.model, X)
    m = evaluate(feats["label"].to_numpy(), p, list(LABELS))
    closed = pl.Series(scorer.routes(evidence, feats, p)) == "fast_path"
    return {"macro_f1": round(m["macro_f1"], 4), "tp_missed_rate": round(m["tp_missed_rate"], 4),
            "closed": round(closed.mean(), 4), "attacks_closed": int((closed & (feats["label"] == TP)).sum())}


def report(scorer: Scorer, evidence: pl.LazyFrame, file: int = FILE, after: int = AFTER) -> dict:
    """`evidence`: the new organisations' rows. `closed`: what the router's threshold would close there without a person
    or the agents; the app does not let it."""
    seen = in_order(evidence)
    later = seen.filter(pl.col("nth").is_between(file, file + after - 1))
    # an organisation's detector numbers are its own, as in the app
    evidence = evidence.with_columns(DetectorId=pl.concat_str("OrgId", pl.lit("/"), "DetectorId"))
    rows = evidence.join(later.lazy().select(INCIDENT_KEY), on=INCIDENT_KEY)
    first = seen.filter((pl.col("nth") < file) & pl.col("OrgId").is_in(later["OrgId"].unique().implode())).sample(
        fraction=1, shuffle=True, seed=0)

    def after_grading(incidents: pl.DataFrame, k: int) -> dict:
        graded = incidents.filter(pl.int_range(pl.len()).over("OrgId") < k)
        return measure(scorer.with_history(evidence.join(graded.lazy().select(INCIDENT_KEY), on=INCIDENT_KEY)), rows)
    return {"organisations": later["OrgId"].n_unique(), "incidents": later.height,
            "attacks": int((later["label"] == TP).sum()),
            "graded": {str(k): after_grading(first, k) for k in (0, *LEARN_AT, file)},
            "graded_harmless_only": {str(k): after_grading(first.filter(pl.col("label") != TP), k) for k in LEARN_AT}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=Path("data/processed/train.parquet"))
    ap.add_argument("--test", type=Path, default=Path("data/processed/test.parquet"))
    a = ap.parse_args()
    train = pl.scan_parquet(a.train)
    both = pl.concat([train, pl.scan_parquet(a.test)], how="diagonal_relaxed")  # the model learns from neither for `new`
    new = [o for o in both.select(pl.col("OrgId").unique()).collect()["OrgId"] if crc32(str(o).encode()) % 5 == 0]
    out = report(train_without(train, new), both.filter(pl.col("OrgId").is_in(new)))
    Path("results/phase4/new_customer.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
