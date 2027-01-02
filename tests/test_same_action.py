from datetime import datetime, timedelta

import polars as pl

from scripts.same_action import best, involved, likely, people, targets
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
