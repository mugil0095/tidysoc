"""From which chance of a real attack on a person is asked although the model grades the incident otherwise, and what that finds.

- limit: a model that knows only the days before 8 June grades the next three. The lowest limit, in steps of 5%, at which a
  third of the incidents it asks about are real attacks, also without the organisation that has the most of them. A third is
  the bar that was set for the agents' opinion (docs/decisions.md, number 1)
- later_days: that model and that limit on the days after those
- models: every shipped model on all test incidents, alone and next to the rule about similar attacks (triagecrew/similar.py;
  a grade counts a day after its incident began). For new customers: scripts/new_customer.py

  python -m scripts.unsure      # about 25 min -> results/phase4/unsure.json, then scripts/write_results.py
"""

import argparse
import json
from pathlib import Path

import polars as pl

from scripts.new_customer import train_scorer
from scripts.similar_attacks import hits
from scripts.stress import CUT, graded
from triagecrew.data.columns import INCIDENT_KEY, LABELS, TP
from triagecrew.model.train import predict_proba
from triagecrew.score import Scorer, load_bundle

TESTED_FROM = pl.datetime(2024, 6, 11)
LIMITS, BAR = (0.2, 0.25, 0.3, 0.35, 0.4, 0.45), 1 / 3
REST = "without_the_organisation_with_most"


def scored(scorer: Scorer, evidence: pl.LazyFrame) -> pl.DataFrame:
    """Per incident: is it an `attack`, the `chance` of one that the model gives it, and whether it is `shut`: graded otherwise."""
    feats, X = scorer.matrix(evidence)
    p = predict_proba(scorer.model, X)
    return feats.select(*INCIDENT_KEY, attack=pl.col("label") == TP).with_columns(
        chance=pl.Series(p[:, LABELS.index(TP)]), shut=pl.Series(p.argmax(axis=1) != LABELS.index(TP)))


def later_days(train: pl.LazyFrame, test: pl.LazyFrame, cut: pl.Expr) -> pl.DataFrame:
    """scored() for the incidents that began from `cut` on, by a model that knows only the ones that had ended before it."""
    past, later = graded(train).filter(pl.col("last") < cut), graded(test).filter(pl.col("first") >= cut)
    scorer = train_scorer(train.join(past.lazy().select(INCIDENT_KEY), on=INCIDENT_KEY))
    return scored(scorer, test.join(later.lazy().select(INCIDENT_KEY), on=INCIDENT_KEY)).join(later, on=INCIDENT_KEY)


def asked(cases: pl.DataFrame, limit: float) -> dict:
    """What people get to see if they are asked from this chance on."""
    def count(cases: pl.DataFrame) -> dict:
        ask = cases.filter(pl.col("shut") & (pl.col("chance") >= limit))
        return {"incidents": cases.height, "attacks_missed": cases.filter("shut")["attack"].sum(), "cases": ask.height,
                "attacks": ask["attack"].sum()}
    most = cases.filter(pl.col("shut") & (pl.col("chance") >= limit))["OrgId"].mode().sort()[:1].to_list()
    return count(cases) | {REST: count(cases.filter(~pl.col("OrgId").is_in(most)))}


def lowest(cases: pl.DataFrame) -> dict:
    tried = {limit: asked(cases, limit) for limit in LIMITS}
    return {"limit": min(limit for limit, a in tried.items() if all(c["attacks"] >= BAR * c["cases"] > 0 for c in (a, a[REST]))),
            "tried": {f"{limit:.2f}": a for limit, a in tried.items()}}


def main(data: Path, bundles: list[Path], out: Path) -> dict:
    train, test, live, history = (pl.scan_parquet(data / f"{f}.parquet") for f in (
        "train", "test", "evidence_live", "evidence_history"))
    cases = later_days(train, test, CUT)
    result = lowest(cases.filter(pl.col("first") < TESTED_FROM))
    limit = result["limit"]
    result |= {"later_days": asked(cases.filter(pl.col("first") >= TESTED_FROM), limit), "models": {}}
    similar = hits(live, history, hours=(24,)).select(*INCIDENT_KEY, similar=pl.lit(True))
    for bundle in bundles:
        cases = scored(load_bundle(bundle), test)
        shut = cases.filter("shut").join(similar, on=INCIDENT_KEY, how="left")
        more = shut.filter((pl.col("chance") >= limit) & pl.col("similar").is_null())
        result["models"][bundle.name] = {"attacks": cases["attack"].sum(), "asked": asked(cases, limit), "similar": {
            "cases": shut["similar"].sum(), "attacks": shut.filter("similar")["attack"].sum()},
            "on_top": {"cases": more.height, "attacks": more["attack"].sum()}}
    out.write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--models", type=Path, nargs="+", default=[Path("models/v3"), Path("models/v4")])
    ap.add_argument("--out", type=Path, default=Path("results/phase4/unsure.json"))
    a = ap.parse_args()
    print(json.dumps(main(a.data, a.models, a.out), indent=2))
