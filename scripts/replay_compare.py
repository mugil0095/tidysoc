"""Phase 4 numbers on the replay stream: the incidents the Space replays, in its order, scored by the production
model and the candidate side by side (a shadow run measured here, where GUIDE's own grades can check both), plus the
production model's drift against its training profile.

  python -m scripts.replay_compare --production models/v3 --candidate models/v4   # -> its part of results/phase4/replay.json

Several windows, because the router's 1% cap is measured on the whole test split: a short stretch of the stream
can be harder than that (the first 2,000 incidents are).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from triagecrew.data.columns import INCIDENT_KEY, LABELS, TP
from triagecrew.drift import report
from triagecrew.model.train import predict_proba
from triagecrew.replay import first_alert_order
from triagecrew.score import load_bundle


def summarise(both: pl.DataFrame) -> dict:
    """`both`: label (GUIDE's grade, may be null), prod_pred, prod_route, cand_pred, cand_route per incident."""
    n, lab = both.height, both.filter(pl.col("label").is_not_null())
    tp = both.filter(pl.col("label") == TP)

    def share(expr, frame=both):
        return round(frame.select(expr.mean()).item(), 4) if frame.height else None
    return {"n": n, "labelled": lab.height,
            "agreement": share(pl.col("prod_pred") == pl.col("cand_pred")),
            "accuracy": {"production": share(pl.col("prod_pred") == pl.col("label"), lab),
                         "candidate": share(pl.col("cand_pred") == pl.col("label"), lab)},
            "fast_path_share": {"production": share(pl.col("prod_route") == "fast_path"),
                                "candidate": share(pl.col("cand_route") == "fast_path")},
            "route_changes": {
                "to_crew": both.filter((pl.col("prod_route") == "fast_path") & (pl.col("cand_route") == "crew")).height,
                "to_fast_path": both.filter((pl.col("prod_route") == "crew")
                                            & (pl.col("cand_route") == "fast_path")).height},
            "real_attacks": {"n": tp.height,
                             "auto_closed_production": tp.filter(pl.col("prod_route") == "fast_path").height,
                             "auto_closed_candidate": tp.filter(pl.col("cand_route") == "fast_path").height,
                             "newly_auto_closed": tp.filter((pl.col("prod_route") == "crew")
                                                            & (pl.col("cand_route") == "fast_path")).height}}


def _scored(bundle: Path, evidence: pl.LazyFrame) -> tuple[pl.DataFrame, np.ndarray, str]:
    scorer = load_bundle(bundle)
    feats, X = scorer.matrix(evidence)
    proba = predict_proba(scorer.model, X)
    pred = np.asarray(LABELS)[proba.argmax(axis=1)]
    frame = feats.select(*INCIDENT_KEY, "label").with_columns(
        pl.Series("pred", pred), pl.Series("route", scorer.routes(evidence, feats, proba)))
    return frame, X, json.loads((bundle / "model.json").read_text())["version"]


def compare(production: Path, candidate: Path, evidence: Path, n: int) -> dict:
    keys = first_alert_order(evidence, n).select(INCIDENT_KEY)
    lf = pl.scan_parquet(evidence).join(keys.lazy(), on=INCIDENT_KEY)
    prod, X, prod_v = _scored(production, lf)
    cand, _, cand_v = _scored(candidate, lf)
    drift = report(json.loads((production / "drift_reference.json").read_text()), X, prod["pred"].to_list())
    both = prod.rename({"pred": "prod_pred", "route": "prod_route"}).join(
        cand.select(*INCIDENT_KEY, pl.col("pred").alias("cand_pred"), pl.col("route").alias("cand_route")),
        on=INCIDENT_KEY)
    return {"first": keys.height, "production": prod_v, "candidate": cand_v,
            "drift": {k: drift[k] for k in ("n", "level", "pred_psi", "pred_mix", "ref_pred_mix")}
                     | {"worst_features": drift["features"][:5]},
            "shadow": summarise(both)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--production", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--evidence", type=Path, default=Path("data/processed/evidence_live.parquet"))
    ap.add_argument("--n", type=int, nargs="+", default=[2000, 10000, 50000])
    ap.add_argument("--out", type=Path, default=Path("results/phase4/replay.json"))
    a = ap.parse_args()
    windows = [compare(a.production, a.candidate, a.evidence, n) for n in a.n]
    others = [w for w in json.loads(a.out.read_text())["windows"] if w["candidate"] != windows[0]["candidate"]]
    a.out.write_text(json.dumps({"stream": f"{a.evidence.name}, in the replay's first-alert order",
                                 "windows": others + windows}, indent=2))
    for w in windows:
        print(w["first"], w["drift"]["level"], w["shadow"]["accuracy"], w["shadow"]["real_attacks"])
