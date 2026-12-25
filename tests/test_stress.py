from triagecrew.data.columns import BP, FP, TP


def test_later_days_shows_the_attacks_that_a_threshold_from_earlier_days_lets_through(make_evidence, monkeypatch):
    import scripts.new_customer as new_customer
    from scripts.stress import later_days

    monkeypatch.setattr(new_customer, "CAP_CONFIDENCE", None)  # these few attacks cannot prove 1% at 95% confidence

    def incidents(first_id, day, attack, n=120):
        """Every third one is a real attack; `attack` is what those look like that day."""
        return [{"OrgId": i % 5, "IncidentId": first_id + i, "AlertId": 1, "DetectorId": 1, "EntityType": "User",
                 "Timestamp": f"2024-06-{day:02d}T06:00:00.000Z", "IncidentGrade": (TP, BP, FP)[i % 3],
                 "Category": (attack, "Discovery", "Exfiltration")[i % 3]} for i in range(n)]
    train = make_evidence(incidents(0, 5, "InitialAccess") + incidents(1000, 9, "Discovery"))  # attacks change on the 9th
    test = make_evidence(incidents(2000, 5, "InitialAccess") + incidents(3000, 10, "Discovery"))
    r = later_days(train.lazy(), test.lazy())
    assert (r["train_incidents"], r["test_incidents"]) == (120, 120)  # before the 8th, and from then on
    assert (r["earlier_days"]["closed"], r["earlier_days"]["attacks_closed"]) == (1.0, 1.0)
    assert r["all_days"]["attacks_closed"] < 0.5  # it has seen that such incidents can be attacks
    assert r["all_days"]["attacks_closed"] < r["all_days"]["closed"]
    history = new_customer.train_scorer(train.lazy()).encoders
    assert set(history["OrgId"]["table"]) == set("01234") and set(history["top_detector"]["table"]) == {"1"}
