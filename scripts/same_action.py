"""How many decisions people save when one approval settles every case that waits for the same action (same_action() in
crew/graph.py) and for some days new ones too (approved_before() in worker.py), how often the cases settled in these two ways are
real attacks, and how many actions should not run at all.

- hours: all test incidents that the model grades as real attacks. The agents cannot run on that many, so a fixed rule picks the
  action: isolate the device, else contain the account, else block the address or link, and of several the one in most rows.
  People decide some hours after a case came in, the oldest first. They approve a real attack, which settles all that wait for
  the same action by then, and reject anything else for itself
- later: for how many days an approval may count, and from which chance of a real attack on. The model in use has learned from
  incidents of the same days as the test, so this is tested with two more that know only earlier days (CUTS). Chosen on the
  organisations with even numbers for all three at once (best()), tested once on the `others`. `chances`: all organisations.
  Every device and account of a later case has to be in a case that was approved
- live: what waits for approval on the live demo, with the actions that its agents proposed, next to what the rule picks there

  python -m scripts.same_action --app https://...      # about 25 min -> results/phase4/same_action.json, then scripts/write_results.py
"""

import argparse
import json
from datetime import timedelta
from pathlib import Path

import polars as pl

from scripts.eval_agents import visit
from scripts.stress import CUT, graded
from scripts.unsure import TESTED_FROM, later_days, scored
from triagecrew.crew.store import FIRST_UPLOAD_ORG
from triagecrew.data.columns import ACCOUNT_COLS, DEVICE_COLS, INCIDENT_KEY, MISSING_IDS
from triagecrew.score import load_bundle
from triagecrew.similar import _values

THINGS = ("DeviceName", "AccountUpn", "AccountName", "AccountSid", "IpAddress", "Url")  # the rule's order
ACTION = ["OrgId", "column", "on"]
HOURS, DAY = (4, 24, 72), 24
DAYS, CHANCES, BAR = (1, 2, 3, 5, 7), (0, .5, .6, .7, .8, .9, .95, .98, .99), .99  # the data covers little more than two weeks
CUTS = {"8 June": CUT, "11 June": TESTED_FROM}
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


def best(*tests: pl.DataFrame) -> dict:
    """Of the DAYS for which an approval may count and the CHANCES from which on: the two that save the most decisions while in each
    of the `tests` at least BAR of the later cases settled by it are real attacks, also without its ten biggest organisations."""
    tried = {(days, sure): [people(cases, DAY, days, sure) for cases in tests] for days in DAYS for sure in CHANCES}
    good = [limits for limits, got in tried.items() if all(n["later_attacks"] >= BAR * n["later"] for g in got for n in (total(g), total(rest(g))))]
    days, sure = min(good, key=lambda limits: sum(g["decisions"].sum() for g in tried[limits]))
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
    train, test, evidence = (pl.scan_parquet(data / f"{f}.parquet") for f in ("train", "test", "evidence_live"))
    cases = scored(load_bundle(bundle), test).join(graded(test), on=INCIDENT_KEY)
    found = cases.filter(~pl.col("shut"))
    known = involved(evidence, likely(evidence, found))
    by_hours = {h: people(known, h) for h in HOURS}
    day = by_hours[DAY]
    big = day.filter(pl.col("cases") >= BIG)
    tests = {bundle.name: known}
    for date, cut in CUTS.items():
        tests[date] = involved(evidence, likely(evidence, later_days(train, test, cut).filter(~pl.col("shut"))))
    limits = best(*(some.filter(pl.col("OrgId") % 2 == 0) for some in tests.values()))

    def later(some: pl.DataFrame, hours: int, days: int, sure: float) -> dict:
        got = people(some, hours, days, sure)
        return total(got) | {"without_the_ten_biggest": total(rest(got))}
    now = waiting(app).join(cases.select(*INCIDENT_KEY, "attack"), on=INCIDENT_KEY)
    result = {"model": bundle.name, "graded_as_attacks": found.height, "attacks": found["attack"].sum(), "with_a_target": known.height, **targets(known),
              "hours": {str(h): total(some) for h, some in by_hours.items()}, "without_the_ten_biggest": total(rest(day)),
              "later": limits | {"bar": BAR, "all": {str(h): later(known, h, **limits) for h in HOURS}, "tests": {name: {
                  "before": total(people(some, DAY)), "chances": {str(sure): later(some, DAY, limits["days"], sure) for sure in CHANCES},
                  "others": {str(h): later(some.filter(pl.col("OrgId") % 2 == 1), h, **limits) for h in HOURS}} for name, some in tests.items()}},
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
