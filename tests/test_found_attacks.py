import polars as pl


def test_spot_checks_are_compared_with_as_many_random_ones(monkeypatch):
    from scripts import found_attacks

    monkeypatch.setattr(found_attacks, "LEAST_SURE_OF", 4)
    monkeypatch.setattr(found_attacks, "SPOT_CHECK_RATE", 0.25)
    shut = pl.DataFrame({"p_TP": [.1, .9, .2, .3, .1, .2, .1, .4, .9, .9],  # .9 and .4 are picked; the last two wait
                         "attack": [False, True, False, False, False, False, False, True, True, False]})
    # and a quarter of the 8 others at random: 2 checks, which find a quarter of the third attack
    assert found_attacks.spot_checks(shut) == {"checks": 4, "found": 2, "found_at_random": 1}


# people see 1 and 2; the others closed without them
CASES = pl.DataFrame({"OrgId": 1, "IncidentId": [1, 2, 3, 4, 5, 6, 7], "shut": [False] * 2 + [True] * 5,
                      "attack": [True, False, True, True, False, True, True]}, schema_overrides={"OrgId": pl.Int64})
LINK = {"schema": ["OrgId", "IncidentId", "IncidentId_other"], "orient": "row"}


def test_closed_cases_come_back_through_the_alerts_they_share_with_a_known_attack():
    from scripts.found_attacks import come_back, same_alert

    alerts = pl.DataFrame([(1, 1, 10, 0), (1, 3, 10, 0),  # 3 shares one with the attack 1
                           (1, 3, 11, 0), (1, 4, 11, 0),  # 4 with 3, once that is known
                           (1, 3, 12, 0), (1, 5, 12, 0),  # so does 5, which is harmless
                           (1, 2, 13, 0), (1, 6, 13, 0),  # 6 only with a harmless one
                           (1, 1, 14, 0), (1, 7, 14, 1), (2, 7, 10, 0)],  # another detector, another organisation
                          schema=["OrgId", "IncidentId", "AlertId", "DetectorId"], orient="row")
    assert sorted(come_back(CASES, same_alert(alerts))["IncidentId"]) == [3, 4, 5]


def test_what_a_most_similar_attack_brings_back_counts_on_top_of_what_shared_alerts_do():
    from scripts.found_attacks import counts

    before = CASES.with_columns(shut=pl.col("IncidentId") > 1)
    alert = pl.DataFrame([(1, 3, 1), (1, 7, 4)], **LINK)
    near = pl.DataFrame([(1, 2, 1), (1, 3, 1), (1, 4, 3), (1, 5, 1), (1, 6, 90), (1, 7, 1)], **LINK).with_columns(
        soon=pl.col("IncidentId") != 7)  # 7 began too long after 1
    old = pl.DataFrame([(1, 90), (2, 91)], schema=["OrgId", "IncidentId"], orient="row")  # from the training file

    def n(cases, attacks):
        return {"cases": cases, "attacks": attacks, "most_in_one_organisation": cases, "attacks_there": attacks}
    assert counts(before, CASES, alert, near, old) == {
        "asked": n(1, 0), "closed": n(5, 4), "linked": n(1, 1), "similar": n(4, 3) | {"most_at_once": 1}, "later": n(0, 0)}  # 4 leads to 7
    late = counts(before, CASES, alert, near.with_columns(soon=pl.col("IncidentId") < 4), old)  # 4 began too long after 3, and so on
    assert late["similar"] == n(0, 0) | {"most_at_once": 0} and late["later"] == n(4, 3)
    assert counts(before, CASES, alert, near)["similar"] == n(3, 2) | {"most_at_once": 1}
    nothing = counts(CASES, CASES, alert.clear(), near.clear())
    assert nothing == {"asked": n(0, 0), "closed": n(5, 4), "linked": n(0, 0), "similar": n(0, 0) | {"most_at_once": 0}, "later": n(0, 0)}
