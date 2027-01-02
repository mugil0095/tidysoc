"""How many decisions people save when one approval settles every case that waits for the same action (same_action() in
crew/graph.py) and for some days new ones too (approved_before() in worker.py), how often the cases settled in these two ways are
real attacks, and how many actions should not run at all.

- hours: all test incidents that the model grades as real attacks. The agents cannot run on that many, so a fixed rule picks the
  action: isolate the device, else contain the account, else block the address or link, and of several the one in most rows.
  People decide some hours after a case came in, the oldest first. They approve a real attack, which settles all that wait for
  the same action by then, and reject anything else for itself
- later: for how many days an approval may count, and from which chance of a real attack on. Chosen on the organisations with
  even numbers (best()), tested once on the `others`. Every device and account of a later case has to be in a case that was
  approved. `no_limits`: without that, and whatever the chance
- live: what waits for approval on the live demo, with the actions that its agents proposed, next to what the rule picks there

  python -m scripts.same_action --app https://...      # about 6 min -> results/phase4/same_action.json, then scripts/write_results.py
"""

import argparse
import json
from datetime import timedelta
from pathlib import Path

import polars as pl

from scripts.eval_agents import visit
from scripts.stress import graded
from scripts.unsure import scored
from triagecrew.crew.store import FIRST_UPLOAD_ORG
from triagecrew.data.columns import ACCOUNT_COLS, DEVICE_COLS, INCIDENT_KEY, MISSING_IDS
from triagecrew.score import load_bundle
from triagecrew.similar import _values

THINGS = ("DeviceName", "AccountUpn", "AccountName", "AccountSid", "IpAddress", "Url")  # the rule's order
ACTION = ["OrgId", "column", "on"]
HOURS, DAY = (4, 24, 72), 24
DAYS, CHANCES, BAR = (1, 2, 3, 5, 7), (0, .5, .6, .7, .8, .9, .95), .99  # the data covers little more than two weeks
BIG = 20  # an organisation's share says little with fewer cases


def likely(evidence: pl.LazyFrame, cases: pl.DataFrame) -> pl.DataFrame:
    """The `cases` that have something to act on, with what the rule picks: the `column` and the value it is `on`."""
    rows = evidence.join(cases.lazy().select(INCIDENT_KEY), on=INCIDENT_KEY, how="semi")
    found = [rows.select(*INCIDENT_KEY, on=pl.col(c).cast(pl.String)).filter(pl.col("on") != MISSING_IDS[c])
             .group_by(*INCIDENT_KEY, "on").len().collect(engine="streaming").with_columns(column=pl.lit(c), rank=pl.lit(rank))
             for rank, c in enumerate(THINGS)]
    best = pl.concat(found).sort("rank", "len", "on", descending=[False, True, False]).unique(INCIDENT_KEY, keep="first", maintain_order=True)
    return cases.join(best.select(*INCIDENT_KEY, "column", "on"), on=INCIDENT_KEY)


def involved(evidence: pl.LazyFrame, cases: pl.DataFrame) -> pl.DataFrame:
    """The `cases` with the `ids` of every device and account in them."""
    rows = evidence.join(cases.lazy().select(INCIDENT_KEY), on=INCIDENT_KEY, how="semi")
    ids = _values(rows, (*DEVICE_COLS, *ACCOUNT_COLS)).group_by(INCIDENT_KEY).agg(ids=pl.col("value").unique())
    return cases.join(ids.collect(engine="streaming"), on=INCIDENT_KEY, how="left")


def people(cases: pl.DataFrame, hours: float, days: float = 0, sure: float = 0) -> pl.DataFrame:
    """Per organisation: its `cases`, the `decisions` they take, how many of them are settled `along` with another one, and how
    many of those are `attacks`. An approval counts for some `days`: it settles `later` cases too to which the model gives a
    chance from `sure` on, unless something is involved there that was in none of the cases settled by then."""
    out = []
    for (org, *_), same in cases.sort("first", *INCIDENT_KEY).group_by(ACTION, maintain_order=True):
        wait, decisions, along, later = [(*case, frozenset(ids or ())) for *case, ids in same.select(
            "first", "attack", "chance", "ids").iter_rows()], 0, [], []
        while wait:
            (came, attack, _, ids), *wait = wait
            decisions += 1
            if attack:
                by_then, left = came + timedelta(hours=hours), []
                seen = {ids} | {ids for t, _, _, ids in wait if t <= by_then}
                for t, a, p, ids in wait:
                    if t <= by_then:
                        along.append(a)
                    elif t <= by_then + timedelta(days=days) and p >= sure and any(ids <= other for other in seen):
                        later.append(a)
                    else:
                        left.append((t, a, p, ids))
                wait = left
        out.append((org, same.height, decisions, len(along), sum(along), len(later), sum(later)))
    return pl.DataFrame(out, ["OrgId", "cases", "decisions", "along", "attacks", "later", "later_attacks"], orient="row").group_by("OrgId").sum()


def total(some: pl.DataFrame) -> dict:
    return some.drop("OrgId").sum().row(0, named=True)


def rest(some: pl.DataFrame) -> pl.DataFrame:
    """Without the ten organisations with the most cases."""
    return some.sort("cases", "OrgId", descending=True)[10:]


def best(cases: pl.DataFrame) -> dict:
    """Of the DAYS for which an approval may count and the CHANCES from which on: the two that save the most decisions while at least
    BAR of the later cases settled by it are real attacks, also without the ten biggest organisations."""
    tried = {(days, sure): people(cases, DAY, days, sure) for days in DAYS for sure in CHANCES}
    good = [limits for limits, got in tried.items() if all(n["later_attacks"] >= BAR * n["later"] for n in (total(got), total(rest(got))))]
    days, sure = min(good, key=lambda limits: tried[limits]["decisions"].sum())
    return {"days": days, "sure": sure}


def targets(cases: pl.DataFrame) -> dict:
    """How many different things the actions are on, and for how many none of the cases that ask for the action is a real attack."""
    attacks = cases.group_by(ACTION).agg(pl.col("attack").any())["attack"]
    return {"targets": attacks.len(), "harmless": (~attacks).sum()}


def waiting(app: str) -> pl.DataFrame:
    """What waits for approval on the live demo: the action that its agents proposed."""
    alerts = visit(app, "/api/cases", visit(app, "/session")["token"])
    return pl.DataFrame([dict(zip(INCIDENT_KEY, map(int, c["case_id"].split(":")))) | {
        "column": c["proposal"]["target_col"], "on": c["proposal"]["target_value"]} for c in alerts
        if c["status"] == "awaiting_approval" and int(c["case_id"].split(":")[0]) < FIRST_UPLOAD_ORG])


def main(data: Path, bundle: Path, app: str, out: Path) -> dict:
    test, evidence = pl.scan_parquet(data / "test.parquet"), pl.scan_parquet(data / "evidence_live.parquet")
    cases = scored(load_bundle(bundle), test).join(graded(test), on=INCIDENT_KEY)
    found = cases.filter(~pl.col("shut"))
    known = involved(evidence, likely(evidence, found))
    by_hours = {h: people(known, h) for h in HOURS}
    day = by_hours[DAY]
    big = day.filter(pl.col("cases") >= BIG)
    others, limits = known.filter(pl.col("OrgId") % 2 == 1), best(known.filter(pl.col("OrgId") % 2 == 0))

    def later(some: pl.DataFrame) -> dict:
        return {str(h): total(got) | {"without_the_ten_biggest": total(rest(got))} for h in HOURS for got in [people(some, h, **limits)]}
    now = waiting(app).join(cases.select(*INCIDENT_KEY, "attack"), on=INCIDENT_KEY)
    result = {"model": bundle.name, "graded_as_attacks": found.height, "attacks": found["attack"].sum(), "with_a_target": known.height, **targets(known),
              "hours": {str(h): total(some) for h, some in by_hours.items()}, "without_the_ten_biggest": total(rest(day)),
              "later": limits | {"bar": BAR, "all": later(known), "others": later(others), "others_before": total(people(others, DAY)),
                                 "no_limits": total(people(known.with_columns(ids=None), DAY, limits["days"]))},
              "organisations": {"with_at_least": BIG, "number": big.height,
                                "median_saving": (1 - big["decisions"] / big["cases"]).median()},
              "live": {"waiting": now.height, **targets(now), "attacks": now["attack"].sum(),
                       "mixed": now.group_by(ACTION).agg(pl.col("attack").n_unique()).filter(pl.col("attack") > 1).height,
                       "actions_by_the_rule": likely(evidence, now.select(INCIDENT_KEY)).select(ACTION).n_unique()}}
    out.write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--model", type=Path, default=Path("models/v4"))
    ap.add_argument("--app", required=True, help="the live demo's address")
    ap.add_argument("--out", type=Path, default=Path("results/phase4/same_action.json"))
    a = ap.parse_args()
    print(json.dumps(main(a.data, a.model, a.app, a.out), indent=2))
