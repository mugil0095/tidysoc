from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from scripts import same_action
from scripts.same_action import best, involved, likely, people, targets
from scripts.stress import graded
from scripts.write_results import render_same_action
from triagecrew.data.columns import MISSING_IDS


def cases(*rows):
    """(organisation, what the action is on, came in after how many hours, is it a real attack, the chance of one that the model
    sees, the devices and accounts that it involves, one letter each)"""
    def case(i, org, on, hours, attack, chance=.99, ids="x"):
        return {"OrgId": org, "IncidentId": i, "column": "AccountUpn", "on": on, "attack": attack, "chance": chance, "ids": [*ids],
                "first": datetime(2024, 6, 1) + timedelta(hours=hours)}
    return pl.DataFrame([case(i, *row) for i, row in enumerate(rows)])


def test_an_approval_settles_what_came_in_by_then_and_a_rejection_only_its_own_case():
    got = people(cases((1, "A", 0, True), (1, "A", 1, True), (1, "A", 2, False), (1, "A", 30, True),
                       (1, "B", 0, False), (1, "B", 1, True), (1, "B", 2, True), (2, "A", 1, True)), hours=24)
    none = {"later": 0, "later_attacks": 0}
    assert got.sort("OrgId").to_dicts() == [
        {"OrgId": 1, "cases": 7, "decisions": 4, "along": 3, "attacks": 2} | none,
        {"OrgId": 2, "cases": 1, "decisions": 1, "along": 0, "attacks": 0} | none]
    assert people(cases((1, "A", 0, True), (1, "A", 5, True)), hours=4)["decisions"].to_list() == [2]


def test_for_some_days_an_approval_settles_new_cases_too_if_the_model_is_sure_of_them():
    some = cases((1, "A", 0, True), (1, "A", 24, True), (1, "A", 30, False), (1, "A", 31, True, .8), (1, "A", 50, True), (1, "A", 72, True),
                 (1, "A", 80, True), (1, "B", 40, True))  # approved after 24 and, as the model is not sure of that one, after 55 hours
    [got] = people(some, hours=24, days=2, sure=.9).to_dicts()
    assert got == {"OrgId": 1, "cases": 8, "decisions": 3, "along": 1, "attacks": 1, "later": 4, "later_attacks": 3}


def test_a_later_case_asks_a_person_if_it_involves_something_that_no_approved_one_did():
    some = cases((1, "A", 0, True, .99, "x"), (1, "A", 1, True, .99, "xy"), (1, "A", 30, True, .99, "xy"), (1, "A", 31, True, .99, "yz"),
                 (1, "A", 60, True, .99, "z"), (1, "A", 61, True, .99, ""))
    [got] = people(some, hours=24, days=2).to_dicts()
    assert (got["decisions"], got["along"], got["later"]) == (2, 1, 3)
    assert people(some.with_columns(ids=None), hours=24, days=2)["decisions"].to_list() == [1]  # as if that did not matter


def test_the_longest_and_least_strict_limits_count_at_which_hardly_any_harmless_case_is_settled_unseen():
    later = [(1, "A", 30 + .6 * i, True) for i in range(99)] + [(1, "A", 140, False)]  # the fifth day brings the first harmless one
    unsure = [(1, "A", 130, False, .55), (1, "A", 131, False, .55)]
    assert best(cases((1, "A", 0, True), *later, *unsure)) == {"days": 5, "sure": .6}  # 99 of 100
    assert best(cases((1, "A", 0, True), *later[1:], *unsure)) == {"days": 3, "sure": 0}  # 98 of 99
    big = [(org, "A", hour, True) for org in range(2, 12) for hour in (0, *range(30, 140))]
    assert best(cases((1, "A", 0, True), *later[1:], *unsure, *big)) == {"days": 3, "sure": 0}  # the ten biggest do not hide that


def test_the_limits_have_to_hold_in_every_test():
    good = [(1, "A", 30 + .6 * i, True) for i in range(50)]
    model, older = cases((1, "A", 0, True), *good), cases((1, "A", 0, True), *good, (1, "A", 40, False, .95))  # 50 of 51
    assert best(model) == {"days": 2, "sure": 0} and best(older) == best(older, model) == best(model, older) == {"days": 2, "sure": .98}


def test_an_action_hits_something_harmless_if_no_case_that_asks_for_it_is_a_real_attack():
    some = cases((1, "A", 0, False), (1, "A", 1, True), (1, "B", 0, False), (1, "B", 1, False), (2, "A", 0, False))
    assert targets(some) == {"targets": 3, "harmless": 2}


def test_the_rule_takes_the_device_else_the_account_else_the_address_and_of_several_the_most_frequent(make_evidence):
    def row(incident, **seen):
        return {"Id": incident, "OrgId": 1, "IncidentId": incident, **seen}
    evidence = make_evidence([
        row(1, DeviceName=7, AccountUpn=5), row(1, DeviceName=8), row(1, DeviceName=8), row(1, AccountUpn=5),
        row(2, DeviceName=MISSING_IDS["DeviceName"], AccountUpn=6, IpAddress=9), row(3, IpAddress=9), row(4, FileName=3),
        row(5, DeviceName=7)])
    evidence = evidence.with_columns(pl.col("OrgId", "IncidentId").cast(pl.Int64)).lazy()
    some = pl.DataFrame({"OrgId": [1] * 4, "IncidentId": [1, 2, 3, 4]})
    assert [sorted(ids or []) for ids in involved(evidence, some).sort("IncidentId")["ids"].to_list()] == [
        ["AccountUpn:5", "DeviceName:7", "DeviceName:8"], ["AccountUpn:6"], [], []]
    assert likely(evidence, some).sort("IncidentId").select("IncidentId", "column", "on").rows() == [
        (1, "DeviceName", "8"), (2, "AccountUpn", "6"), (3, "IpAddress", "9")]  # 4 has nothing to act on, 5 was not asked for


def test_the_whole_report_tests_the_limits_on_later_days_too(make_evidence, tmp_path, monkeypatch):
    """Every organisation has one harmless case, after 110 hours. v4 is not fooled by it. The models that know only earlier days are: a
    little less sure of it than of the attacks at organisations with even numbers, and just as sure at the others."""
    hours = (0, 1, 50, 80, 110, 150, 151)  # the last one is not graded as an attack
    rows = [{"OrgId": org, "IncidentId": 1000 * org + h, "AlertId": h, "DeviceName": org, "IncidentGrade": ("TruePositive", "FalsePositive")[h == 110],
             "Timestamp": (datetime(2024, 6, 8) + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%S.000Z")} for org in range(24) for h in hours]
    for file, some in (("train", rows[:1]), ("test", rows), ("evidence_live", rows)):
        make_evidence(some).with_columns(pl.col("OrgId", "IncidentId").cast(pl.Int64)).write_parquet(tmp_path / f"{file}.parquet")
    hour = pl.col("IncidentId") % 1000

    def scored(model, test, unsure=.1):
        return test.select("OrgId", "IncidentId").unique().collect().with_columns(
            attack=hour != 110, chance=pl.when(hour == 110).then(unsure).otherwise(.99), shut=hour == 151)
    cuts = []

    def later_days(train, test, cut):
        cuts.append(cut)
        assert train.collect().height == 1
        return scored(None, test, pl.when(pl.col("OrgId") % 2 == 0).then(.97).otherwise(.99)).join(graded(test), on=["OrgId", "IncidentId"])
    monkeypatch.setattr(same_action, "load_bundle", lambda folder: None)
    monkeypatch.setattr(same_action, "scored", scored)
    monkeypatch.setattr(same_action, "later_days", later_days)
    monkeypatch.setattr(same_action, "waiting", lambda app: pl.DataFrame({"OrgId": [1], "IncidentId": [1000], "column": ["DeviceName"], "on": ["1"]}))
    monkeypatch.setattr(same_action, "BIG", 4)
    got = same_action.main(tmp_path, Path("models/v4"), "", tmp_path / "out.json")
    later = got["later"]
    v4, older = later["tests"]["v4"], later["tests"]["11 June"]
    assert (later["days"], later["sure"]) == (7, .98)
    assert list(later["tests"]) == ["v4", *(f"{pl.select(cut).item().day} June" for cut in cuts)] == ["v4", "8 June", "11 June"]

    def settled(n):
        return n["cases"], n["decisions"], n["later"], n["later_attacks"]
    assert [settled(later["all"][h]) for h in ("4", "24", "72")] == [(144, 48, 72, 72), (144, 48, 72, 72), (144, 48, 48, 48)]
    assert settled(v4["before"]) == settled(older["before"]) == (144, 120, 0, 0)
    assert settled(v4["chances"]["0.5"]) == (144, 48, 72, 72) and settled(older["chances"]["0.95"]) == (144, 24, 96, 72)
    assert settled(older["others"]["72"]) == (72, 12, 36, 24)  # at these it does not hold, and the report says so
    assert settled(older["others"]["72"]["without_the_ten_biggest"]) == (12, 2, 6, 4)
    text = "\n".join(render_same_action(got, {"v4": {"trust": {"graded": 20}, "approved_before": [{"later": 9, "later_attacks": 9}]}}))
    assert "| One that knows only the days before 11 June, from then on | 83.3% fewer, 75.00% (75.00%) |" in text and "at least 66.67% of" in text
