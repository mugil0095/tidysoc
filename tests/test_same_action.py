from datetime import datetime, timedelta

import polars as pl

from scripts.same_action import likely, people, targets
from triagecrew.data.columns import MISSING_IDS


def cases(*rows):
    """(organisation, what the action is on, came in after how many hours, is it a real attack)"""
    return pl.DataFrame([{"OrgId": org, "IncidentId": i, "column": "AccountUpn", "on": on, "attack": attack,
                          "first": datetime(2024, 6, 1) + timedelta(hours=hours)}
                         for i, (org, on, hours, attack) in enumerate(rows)])


def test_an_approval_settles_what_came_in_by_then_and_a_rejection_only_its_own_case():
    got = people(cases((1, "A", 0, True), (1, "A", 1, True), (1, "A", 2, False), (1, "A", 30, True),
                       (1, "B", 0, False), (1, "B", 1, True), (1, "B", 2, True), (2, "A", 1, True)), hours=24)
    assert got.sort("OrgId").to_dicts() == [
        {"OrgId": 1, "cases": 7, "decisions": 4, "along": 3, "attacks": 2},
        {"OrgId": 2, "cases": 1, "decisions": 1, "along": 0, "attacks": 0}]
    assert people(cases((1, "A", 0, True), (1, "A", 5, True)), hours=4)["decisions"].to_list() == [2]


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
    assert likely(evidence, some).sort("IncidentId").select("IncidentId", "column", "on").rows() == [
        (1, "DeviceName", "8"), (2, "AccountUpn", "6"), (3, "IpAddress", "9")]  # 4 has nothing to act on, 5 was not asked for
