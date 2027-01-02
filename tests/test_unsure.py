import json
from pathlib import Path

import polars as pl
import pytest

from scripts import unsure
from scripts.unsure import LIMITS, REST, asked, later_days, lowest
from tests.test_new_customer import by_history
from triagecrew.data.columns import BP, TP
from triagecrew.worker import ASK_FROM


def cases(*rows):
    """(organisation, chance of an attack, how many, how many of them are attacks): none of them graded as an attack."""
    return pl.DataFrame([{"OrgId": org, "chance": p, "attack": i < attacks, "shut": True} for org, p, n, attacks in rows for i in range(n)])


def test_it_counts_what_people_get_to_see_from_a_chance_on():
    some = pl.concat([cases((1, .4, 3, 1), (2, .3, 1, 1), (2, .1, 2, 1)), cases((1, .9, 4, 4)).with_columns(shut=pl.lit(False))])
    assert asked(some, .3) == {"incidents": 10, "attacks_missed": 3, "cases": 4, "attacks": 2,
                               REST: {"incidents": 3, "attacks_missed": 2, "cases": 1, "attacks": 1}}
    assert asked(some, .4)["cases"] == 3  # those graded as attacks go to a person anyway


@pytest.mark.parametrize("rows, limit", [
    ([(1, .45, 6, 2), (2, .45, 3, 1), (2, .25, 3, 1), (3, .25, 3, 1), (3, .2, 9, 0)], .25),  # 45% would do as well
    ([(1, .25, 90, 90), (2, .25, 9, 0), (2, .3, 3, 1), (3, .4, 3, 1)], .3),  # one organisation does not decide for the others
])
def test_the_limit_is_the_lowest_one_where_a_third_are_attacks(rows, limit):
    got = lowest(cases(*rows))
    assert got["limit"] == limit and list(got["tried"]) == [f"{x:.2f}" for x in LIMITS]


def test_without_such_a_limit_nobody_is_asked():
    with pytest.raises(ValueError):
        lowest(cases((1, .4, 9, 2), (2, .4, 9, 2)))  # from 45% on there is nobody left to ask, which proves nothing


def test_later_days_are_graded_by_a_model_that_knows_only_incidents_that_had_ended_before(make_evidence, monkeypatch):
    def incident(i, *days, grade=TP):
        return [{"OrgId": 1, "IncidentId": i, "AlertId": d, "DetectorId": 1, "IncidentGrade": grade, "Timestamp": f"2024-06-{d:02d}T06:00:00.000Z"}
                for d in days]
    learned = []

    def train_scorer(rows):
        learned.append(rows.collect())
        return by_history()
    monkeypatch.setattr(unsure, "train_scorer", train_scorer)
    train = make_evidence(incident(1, 5) + incident(2, 5, 9) + incident(3, 9)).lazy()
    test = make_evidence(incident(4, 5) + incident(5, 7, 9) + incident(6, 8, 9) + incident(7, 9, grade=BP)).lazy()
    got = later_days(train, test, pl.datetime(2024, 6, 8)).sort("IncidentId")
    assert [rows["IncidentId"].cast(pl.Int64).to_list() for rows in learned] == [[1]]
    assert got["IncidentId"].cast(pl.Int64).to_list() == [6, 7] and got["attack"].to_list() == [True, False]
    assert got["first"].dt.day().to_list() == [8, 9] and {"chance", "shut"} <= set(got.columns)


def test_the_app_asks_from_the_limit_that_was_measured():
    assert ASK_FROM == json.loads(Path("results/phase4/unsure.json").read_text())["limit"]
