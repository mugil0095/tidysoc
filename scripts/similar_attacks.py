"""What it finds that a case goes to a person when the most similar earlier incident was a real attack (triagecrew/similar.py).
GUIDE's test incidents, at the organisations that its training file knows; the training incidents play the ones that people
graded before. A grade counts only some hours after its incident began: nobody grades at once. For new customers:
scripts/new_customer.py.

  python -m scripts.similar_attacks      # about 10 min -> results/phase4/similar_attacks.json, then scripts/write_results.py
"""

import argparse
import json
from pathlib import Path

import polars as pl

from scripts.stress import closed
from triagecrew.data.columns import INCIDENT_KEY, LABELS, TP
from triagecrew.score import load_bundle
from triagecrew.similar import SOON, TIME, alike, similar_attacks

HOURS = (0, 4, 8, 24)
AT_ONCE = 500  # incidents compared at a time: a large organisation has 10,000 with the same address


def hits(live: pl.LazyFrame, history: pl.LazyFrame, hours: tuple = HOURS) -> pl.DataFrame:
    """The incidents of `live` that the rule hands to a person and the attack they are like, by the `hours` until a grade counts."""
    out = []
    for some in live.select(INCIDENT_KEY).unique().sort(INCIDENT_KEY).collect().iter_slices(AT_ONCE):
        here = pl.col("OrgId").is_between(pl.lit(some["OrgId"].min()), pl.lit(some["OrgId"].max()))  # both files are sorted by it
        graded = history.filter(here)
        theirs = graded.group_by("OrgId", IncidentId_other="IncidentId").agg(theirs=TIME.min())
        pairs = alike(live.filter(here).join(some.lazy(), on=INCIDENT_KEY), graded).join(theirs, on=["OrgId", "IncidentId_other"])
        pairs = pairs.collect().lazy()
        out += [similar_attacks(pairs.filter(pl.col("theirs") + pl.duration(hours=h) <= pl.col("began"))).select(
            *INCIDENT_KEY, "IncidentId_other", soon=SOON, hours=pl.lit(h)).collect() for h in hours]
    return pl.concat(out)


def report(cases: pl.DataFrame, asked: pl.DataFrame) -> dict:
    """`cases`: `attack`, `pred` and `in_use` (closed by the model alone) of each incident; `asked`: hits()."""
    shut = cases.filter(pl.col("pred") != TP)

    def count(c: pl.DataFrame) -> dict:
        alone = c.filter("in_use")
        return {"cases": c.height, "attacks": c["attack"].sum(), "by_model": alone.height, "attacks_by_model": alone["attack"].sum()}

    def found(hours: int) -> dict:
        got = shut.join(asked.filter(pl.col("hours") == hours), on=INCIDENT_KEY, how="semi")
        most = got["OrgId"].mode().sort()[:1].to_list()
        return count(got) | {"without_the_organisation_with_most": count(got.filter(~pl.col("OrgId").is_in(most)))
                             | {"attacks_missed": shut.filter(~pl.col("OrgId").is_in(most))["attack"].sum()}}
    return {"without_a_person": count(shut), "asked": {str(h): found(h) for h in asked["hours"].unique().sort()}}


def main(data: Path, bundles: list[Path], out: Path) -> dict:
    live, history = (pl.scan_parquet(data / f"evidence_{f}.parquet") for f in ("live", "history"))
    known = history.filter(pl.col("IncidentGrade").is_not_null()).select("OrgId").unique()
    live = live.join(known, on="OrgId", how="semi")
    models = {}
    for bundle in bundles:
        df, proba = closed(load_bundle(bundle), live)
        models[bundle.name] = df.with_columns(attack=pl.col("label") == TP, pred=pl.Series([LABELS[i] for i in proba.argmax(1)]))
    asked = hits(live, history)
    some = next(iter(models.values()))
    result = {"incidents": some.height, "attacks": some["attack"].sum(), "models": {v: report(df, asked) for v, df in models.items()}}
    out.write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--models", type=Path, nargs="+", default=[Path("models/v3"), Path("models/v4")])
    ap.add_argument("--out", type=Path, default=Path("results/phase4/similar_attacks.json"))
    a = ap.parse_args()
    print(json.dumps(main(a.data, a.models, a.out), indent=2))
