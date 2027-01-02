import numpy as np
import polars as pl

from triagecrew.data.columns import LABELS
from triagecrew.score import Scorer

MIX = {"TruePositive": 0.3, "BenignPositive": 0.4, "FalsePositive": 0.3}


class ByHistory:  # stands in for the model: the grade with the largest share in the organisation's history
    classes_ = np.array(LABELS)

    def predict_proba(self, X):
        return np.eye(3)[np.asarray(X).argmax(axis=1)]


def incidents(org, grades):
    return [{"OrgId": org, "IncidentId": f"{900 - i}", "AlertId": "1", "DetectorId": "7", "IncidentGrade": grade,
             "Timestamp": f"2024-06-{i // 24 + 1:02d}T{i % 24:02d}:00:00.000Z"} for i, grade in enumerate(grades)]


def by_history():
    return Scorer(vocabs={"Category": [], "EntityType": [], "SuspicionLevel": [], "LastVerdict": [], "mitre": []},
                  columns=["te_OrgId_TP", "te_OrgId_BP", "te_OrgId_FP"], threshold=0.01, model=ByHistory(),
                  raw_model=None, encoders={"OrgId": {"prior": MIX, "table": {}}})


def test_what_an_agreement_with_people_is_worth_is_measured_on_later_incidents(make_evidence):
    from scripts.new_customer import in_order, trust

    tp, _, fp = LABELS
    evidence = make_evidence(incidents("1", [tp] * 20 + [tp] * 4 + [fp])
                             + incidents("2", [fp] * 20 + [fp, tp, fp, tp, fp])
                             + incidents("3", [tp] * 2 + [fp] * 18 + [fp] * 5)
                             + incidents("4", [tp, fp] * 10 + [tp] * 5)).lazy()
    seen = in_order(evidence)
    graded, later = seen.filter(pl.col("nth") < 20), seen.filter(pl.col("nth") >= 20)
    r = trust(by_history(), evidence, graded, evidence.join(later.lazy().select("OrgId", "IncidentId"), on=["OrgId", "IncidentId"]))
    assert (r["graded"], r["agreed"], r["later"]) == (20, 0.725, 0.85)  # 20, 20, 18 and 0 of 20; 4, 3, 5 and 5 of 5
    # 4 is half attacks: without its own grade each incident looks like the other half, so none agrees. With it, half would
    assert r["same"] == [{"at_least": 0.95, "organisations": 2, "n": 10, "later": 0.7},
                         {"at_least": 0.8, "organisations": 1, "n": 5, "later": 1.0},
                         {"at_least": 0.6, "organisations": 0, "n": 0, "later": 0.0},
                         {"at_least": 0, "organisations": 1, "n": 5, "later": 1.0}]
    assert r["found"] == [{"at_least": 0.8, "organisations": 1, "attacks": 4, "later": 1.0},
                          {"at_least": 0.5, "organisations": 0, "attacks": 0, "later": 0.0},
                          {"at_least": 0, "organisations": 1, "attacks": 5, "later": 1.0}]
    assert r["few_attacks"] == {"fewer_than": 3, "organisations": 2, "attacks": 2, "later": 0.0, "same_later": 0.8}  # 2 and 3


def test_it_counts_the_attacks_a_person_is_asked_about_as_an_earlier_one_looked_like_them(make_evidence):
    from scripts.new_customer import measure

    tp, _, fp = LABELS
    rows = [r | ({"AccountUpn": "A", "DeviceId": "D"} if r["IncidentGrade"] == tp else {})
            for r in incidents("1", [tp] + [fp] * 4 + [tp, tp, fp])]
    m = measure(by_history(), make_evidence(rows[5:]).lazy(), make_evidence(rows[:5]).lazy())
    assert (m["tp_missed_rate"], m["asked"], m["attacks_asked"]) == (1.0, 2, 2)


def test_it_counts_the_attacks_a_person_is_asked_about_as_the_model_was_not_sure(make_evidence, monkeypatch):
    from scripts.new_customer import measure

    tp, _, fp = LABELS
    monkeypatch.setattr(ByHistory, "predict_proba", lambda self, X: np.asarray(X))  # the shares themselves are its chances
    rows = incidents("1", [tp] * 8 + [fp] * 12 + [tp, fp, fp]) + incidents("2", [tp] * 2 + [fp] * 18 + [tp, fp])
    first = [i < 20 for n in (23, 22) for i in range(n)]
    m = measure(by_history(), make_evidence([r for r, f in zip(rows, first) if not f]).lazy(),
                make_evidence([r for r, f in zip(rows, first) if f]).lazy())
    assert (m["tp_missed_rate"], m["asked"], m["attacks_asked"]) == (1.0, 3, 1)  # those of the first, where 4 in 10 were attacks


def test_it_counts_the_later_cases_that_an_approval_would_settle_by_the_models_word(make_evidence, monkeypatch):
    from scripts.new_customer import settled

    tp, _, fp = LABELS
    monkeypatch.setattr(ByHistory, "predict_proba", lambda self, X: np.asarray(X).round(1))  # sure of 1: 96% becomes 100%
    graded = make_evidence(incidents("1", [tp] * 300) + incidents("2", [tp] * 200 + [fp] * 100))

    def later(org):
        return [r | {"AccountUpn": "5", "Timestamp": f"2024-06-{day}T00:00:00.000Z"}
                for r, day in zip(incidents(org, [tp, tp, fp, tp]), (20, 22, 23, 29))]
    got = settled(by_history().with_history(graded.lazy()), make_evidence(later("1") + later("2")).lazy())
    assert got == {"later": 2, "later_attacks": 1}  # none on the 29th, and none in 2, where it is not sure


def test_new_customers_are_measured_after_the_incidents_they_grade(make_evidence):
    from scripts.new_customer import report

    tp, bp, fp = LABELS
    evidence = make_evidence(incidents("1", [tp] * 58) + incidents("2", [fp] * 58)
                             + incidents("3", [fp, tp] * 25 + [tp] * 8)  # half attacks at first, only attacks later
                             + incidents("4", [bp] * 50))  # nothing after its first file: not measured
    r = report(by_history(), evidence.lazy(), after=6)
    assert (r["organisations"], r["incidents"], r["attacks"]) == (3, 18, 12)
    assert r["graded"]["0"] == {"macro_f1": 0.0, "tp_missed_rate": 1.0, "closed": 1.0, "attacks_closed": 12,
                                "asked": 0, "attacks_asked": 0}
    assert r["graded"]["20"]["tp_missed_rate"] < 1 and r["graded"]["20"]["closed"] < 1
    assert r["graded"]["50"]["tp_missed_rate"] <= r["graded"]["20"]["tp_missed_rate"]  # all of the first file
    harmless = r["graded_harmless_only"]["20"]  # nothing to grade in 1, and 3 looks as harmless as 2
    assert (harmless["tp_missed_rate"], harmless["attacks_closed"]) == (1.0, 12)
    assert [sum(group[what] for group in r["trust"]["same"]) for what in ("organisations", "n")] == [3, 18]
    assert r["trust"]["graded"] == 20  # the page compares from the last step on
    assert r["approved_before"] == [{"later": 0, "later_attacks": 0}] * 5  # nothing to act on in these
