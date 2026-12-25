import numpy as np

from triagecrew.data.columns import LABELS
from triagecrew.score import Scorer

MIX = {"TruePositive": 0.3, "BenignPositive": 0.4, "FalsePositive": 0.3}


class ByHistory:  # stands in for the model: the grade with the largest share in the organisation's history
    classes_ = np.array(LABELS)

    def predict_proba(self, X):
        return np.eye(3)[np.asarray(X).argmax(axis=1)]


def test_new_customers_are_measured_after_the_incidents_they_grade(make_evidence):
    from scripts.new_customer import report

    def incidents(org, grades):
        return [{"OrgId": org, "IncidentId": f"{900 - i}", "AlertId": "1", "DetectorId": "7", "IncidentGrade": grade,
                 "Timestamp": f"2024-06-{i // 24 + 1:02d}T{i % 24:02d}:00:00.000Z"} for i, grade in enumerate(grades)]
    tp, bp, fp = LABELS
    evidence = make_evidence(incidents("1", [tp] * 58) + incidents("2", [fp] * 58)
                             + incidents("3", [fp, tp] * 25 + [tp] * 8)  # half attacks at first, only attacks later
                             + incidents("4", [bp] * 50))  # nothing after its first file: not measured
    scorer = Scorer(vocabs={"Category": [], "EntityType": [], "SuspicionLevel": [], "LastVerdict": [], "mitre": []},
                    columns=["te_OrgId_TP", "te_OrgId_BP", "te_OrgId_FP"], threshold=0.01, model=ByHistory(),
                    raw_model=None, encoders={"OrgId": {"prior": MIX, "table": {}}})
    r = report(scorer, evidence.lazy(), after=6)
    assert (r["organisations"], r["incidents"], r["attacks"]) == (3, 18, 12)
    assert r["graded"]["0"] == {"macro_f1": 0.0, "tp_missed_rate": 1.0, "closed": 1.0, "attacks_closed": 12}
    assert r["graded"]["20"]["tp_missed_rate"] < 1 and r["graded"]["20"]["closed"] < 1
    assert r["graded"]["50"]["tp_missed_rate"] <= r["graded"]["20"]["tp_missed_rate"]  # all of the first file
    harmless = r["graded_harmless_only"]["20"]  # nothing to grade in 1, and 3 looks as harmless as 2
    assert (harmless["tp_missed_rate"], harmless["attacks_closed"]) == (1.0, 12)
