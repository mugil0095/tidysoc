"""How many real attacks people find among the cases that closed without them: with spot-checks, because a case shares an alert
with an attack they know of, and because the most similar earlier incident turns out to be an attack (crew/cli.py). Counted on
GUIDE's test incidents as if the agents kept every grade of the model and people confirmed every attack they get to see. Those
that a person is asked about anyway do not close: where the model is not sure (scripts/unsure.py), and where an earlier attack
looks like it (scripts/similar_attacks.py; a grade counts after a day).

Which earlier incidents have a grade decides what similarity finds, so this is counted twice: when people graded all of the
training file, as in those two scripts (`every`), and when there are only the test incidents and people grade those that reach
them (`only_seen`). At a real company the app sees more incidents than in the second count, and people grade fewer than in the first.

  python -m scripts.found_attacks      # about 20 min -> results/phase4/found_attacks.json, then scripts/write_results.py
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


def same_alert(alerts: pl.DataFrame) -> pl.DataFrame:
    """Every incident next to the others that share an alert with it."""
    return alerts.join(alerts, on=["OrgId", "AlertId", "DetectorId"], suffix="_other").filter(
        pl.col("IncidentId") != pl.col("IncidentId_other")).select(*INCIDENT_KEY, "IncidentId_other").unique()


def come_back(cases: pl.DataFrame, link: pl.DataFrame, old: pl.DataFrame | None = None) -> pl.DataFrame:
    """The cases that closed without a person (`shut`) and have a `link` to an attack that people see, or to an `old` one. An
    attack among them is known from then on, and brings back others."""
    link = cases.filter("shut").join(link, on=INCIDENT_KEY)
    known, more = cases.filter(pl.col("attack") & ~pl.col("shut")).select(INCIDENT_KEY), True
    known = known if old is None else pl.concat([known, old])
    while more:
        back = link.join(known, left_on=OTHER, right_on=INCIDENT_KEY, how="semi").select(cases.columns).unique()
        now = pl.concat([known, back.filter("attack").select(INCIDENT_KEY)]).unique()
        known, more = now, now.height > known.height
    return back


def counts(before: pl.DataFrame, cases: pl.DataFrame, alert: pl.DataFrame, near: pl.DataFrame, old: pl.DataFrame | None = None) -> dict:
    """The cases `before` people were asked about those most like an earlier attack, and after: how many more were `asked` about,
    and `closed`. Which of these come back because of a shared `alert` (`linked`), which more because the most similar earlier
    incident of all (`near`) is an attack (`similar`), and which would if it did not have to be `soon` after that one (`later`)."""
    def count(some: pl.DataFrame) -> dict:
        there = some.filter(pl.col("OrgId").is_in(some["OrgId"].mode().sort()[:1].to_list()))
        return {"cases": some.height, "attacks": some["attack"].sum(), "most_in_one_organisation": there.height,
                "attacks_there": there["attack"].sum()}
    shut, linked, soon = cases.filter("shut"), come_back(cases, alert), near.filter("soon")
    more, whole = (come_back(cases, pl.concat([alert, link.select(alert.columns)]).unique(), old).join(linked, on=INCIDENT_KEY, how="anti")
                   for link in (soon, near))
    return {"asked": count(before.filter("shut").join(shut, on=INCIDENT_KEY, how="anti")), "closed": count(shut),
            "linked": count(linked), "similar": count(more) | {
                "most_at_once": soon.join(more, on=INCIDENT_KEY).group_by(OTHER).len()["len"].max() or 0},
            "later": count(whole.join(more, on=INCIDENT_KEY, how="anti"))}


def main(data: Path, bundle: Path, out: Path) -> dict:
    test, live, history = (pl.scan_parquet(data / f"{f}.parquet") for f in ("test", "evidence_live", "evidence_history"))
    df, proba = closed(load_bundle(bundle), test)
    last = test.group_by(INCIDENT_KEY).agg(
        last=pl.col("Timestamp").cast(pl.String).str.to_datetime(TS_FORMAT, strict=False).max()).collect()
    cases = df.with_columns(p_TP=pl.Series(proba[:, 0]), missed=pl.Series(proba.argmax(1) != LABELS.index(TP)),
                            attack=pl.col("label") == TP).join(last, on=INCIDENT_KEY).with_columns(
        shut=pl.col("missed") & (pl.col("p_TP") < ASK_FROM))
    alert = same_alert(test.select(*INCIDENT_KEY, "AlertId", "DetectorId").unique().collect())
    old = history.filter(pl.col("IncidentGrade") == TP).select(INCIDENT_KEY).unique().collect()

    def like(graded: pl.LazyFrame, hours: int) -> pl.DataFrame:
        return hits(live, graded, hours=(hours,)).select(*INCIDENT_KEY, "IncidentId_other", "soon")

    def without(asked: pl.DataFrame) -> pl.DataFrame:
        return cases.join(asked.select(*INCIDENT_KEY, like=pl.lit(True)), on=INCIDENT_KEY, how="left").with_columns(
            shut=pl.col("shut") & pl.col("like").is_null()).sort("last", *INCIDENT_KEY)
    every = without(like(history, 24))
    seen = cases
    for _ in range(2):  # what the rule brings to people they grade too; more rounds change next to nothing
        seen = without(like(test.join(seen.lazy().filter(~pl.col("shut")), on=INCIDENT_KEY, how="semi"), 24))
    report = {"model": bundle.name, "incidents": cases.height, "attacks": cases["attack"].sum(),
              "missed": cases.filter("missed")["attack"].sum(), "closed_by_model": every.filter("shut", "in_use")["attack"].sum(),
              "spot_checks": spot_checks(every.filter("shut")),
              "every": counts(cases, every, alert, like(pl.concat([test, history], how="diagonal_relaxed"), 0), old),
              "only_seen": counts(cases, seen, alert, like(test, 0))}
    out.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--model", type=Path, default=Path("models/v4"))
    ap.add_argument("--out", type=Path, default=Path("results/phase4/found_attacks.json"))
    a = ap.parse_args()
    print(json.dumps(main(a.data, a.model, a.out), indent=2))
