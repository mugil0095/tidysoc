"""How many real attacks people find among the cases that closed without them: with spot-checks, and because a case shares an
alert with an attack they know of. Counted on GUIDE's test incidents as if the agents kept every grade of the model and people
confirmed every attack they get to see. Those that a person is asked about anyway do not close: where the model is not sure
(scripts/unsure.py), and where an earlier attack looks like it (scripts/similar_attacks.py; a grade counts after a day).

  python -m scripts.found_attacks      # about 12 min -> results/phase4/found_attacks.json, then scripts/write_results.py
"""

import argparse
import json
from pathlib import Path

import polars as pl

from scripts.similar_attacks import hits
from scripts.stress import closed
from triagecrew.data.columns import INCIDENT_KEY, LABELS, TP, TS_FORMAT
from triagecrew.score import load_bundle
from triagecrew.worker import ASK_FROM, LEAST_SURE_OF, SPOT_CHECK_RATE

OTHER = ["OrgId", "IncidentId_other"]


def spot_checks(shut: pl.DataFrame) -> dict:
    """`shut`: p_TP and `attack` of the cases that closed without a person, in that order. Random picks count on average."""
    whole = shut.head(shut.height // LEAST_SURE_OF * LEAST_SURE_OF).with_columns(batch=pl.int_range(pl.len()) // LEAST_SURE_OF)
    picks = whole.filter(pl.int_range(pl.len()).over("batch") == pl.col("p_TP").arg_max().over("batch"))
    hits, attacks = picks["attack"].sum(), shut["attack"].sum()
    checks = picks.height + SPOT_CHECK_RATE * (shut.height - picks.height)
    return {"checks": round(checks), "found": round(hits + SPOT_CHECK_RATE * (attacks - hits)),
            "found_at_random": round(checks * attacks / shut.height)}


def come_back(cases: pl.DataFrame, alerts: pl.DataFrame) -> pl.DataFrame:
    """The cases that closed without a person (`shut`) and share an alert with a known attack. An attack among them is known
    from then on, and brings back others."""
    link = alerts.join(alerts, on=["OrgId", "AlertId", "DetectorId"], suffix="_other").filter(
        pl.col("IncidentId") != pl.col("IncidentId_other")).select(*INCIDENT_KEY, "IncidentId_other").unique()
    link = cases.filter("shut").join(link, on=INCIDENT_KEY)
    known, more = cases.filter(pl.col("attack") & ~pl.col("shut")).select(INCIDENT_KEY), True
    while more:
        back = link.join(known, left_on=OTHER, right_on=INCIDENT_KEY, how="semi").select(cases.columns).unique()
        now = pl.concat([known, back.filter("attack").select(INCIDENT_KEY)]).unique()
        known, more = now, now.height > known.height
    return back


def main(data: Path, bundle: Path, out: Path) -> dict:
    test, live, history = (pl.scan_parquet(data / f"{f}.parquet") for f in ("test", "evidence_live", "evidence_history"))
    df, proba = closed(load_bundle(bundle), test)
    like = hits(live, history, hours=(24,)).select(*INCIDENT_KEY, like=pl.lit(True))
    last = test.group_by(INCIDENT_KEY).agg(
        last=pl.col("Timestamp").cast(pl.String).str.to_datetime(TS_FORMAT, strict=False).max()).collect()
    cases = df.with_columns(p_TP=pl.Series(proba[:, 0]), missed=pl.Series(proba.argmax(1) != LABELS.index(TP)),
                            attack=pl.col("label") == TP).join(last, on=INCIDENT_KEY).join(like, on=INCIDENT_KEY, how="left").with_columns(
        shut=pl.col("missed") & (pl.col("p_TP") < ASK_FROM) & pl.col("like").is_null()).sort("last", *INCIDENT_KEY)
    shut = cases.filter("shut")
    back = come_back(cases, test.select(*INCIDENT_KEY, "AlertId", "DetectorId").unique().collect())
    report = {"model": bundle.name, "attacks": cases["attack"].sum(), "missed": cases.filter("missed")["attack"].sum(),
              "closed": {"cases": shut.height, "attacks": shut["attack"].sum(),
                         "attacks_by_model": shut.filter("in_use")["attack"].sum()},
              "spot_checks": spot_checks(shut),
              "linked": {"cases": back.height, "attacks": back["attack"].sum(),
                         "most_in_one_organisation": back["OrgId"].value_counts()["count"].max()}}
    out.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--model", type=Path, default=Path("models/v4"))
    ap.add_argument("--out", type=Path, default=Path("results/phase4/found_attacks.json"))
    a = ap.parse_args()
    print(json.dumps(main(a.data, a.model, a.out), indent=2))
