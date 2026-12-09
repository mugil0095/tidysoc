import pytest

from scripts.eval_crew import summarise

TP, BP, FP = "TruePositive", "BenignPositive", "FalsePositive"


def _r(true, model, crew, status="closed_no_action", reason=None, proposed=None, analyst=None):
    return {"true": true, "model_pred": model, "crew_grade": crew, "status": status, "reason": reason,
            "proposed_action": proposed, "analyst_action": analyst, "llm_calls": 4, "tokens": 5000, "seconds": 20.0}


def test_summary_counts_fixes_breaks_and_escalations():
    recs = [
        _r(TP, BP, TP, "awaiting_approval", proposed="contain_account", analyst="ContainAccount"),  # fix
        _r(BP, BP, FP),                                                                             # break
        _r(FP, FP, FP),
        _r(FP, TP, FP),                                                                             # fix
        _r(TP, TP, None, "escalated", "schema"),                                                    # no verdict
    ]
    s = summarise(recs, planned=5, llm="x")
    assert (s["fixes"], s["breaks"]) == (2, 1)
    assert s["escalations"] == {"schema": 1} and s["escalation_rate"] == pytest.approx(0.2)
    assert s["crew"]["accuracy"] == pytest.approx(3 / 4)   # judged on the 4 cases with a verdict
    assert s["model"]["accuracy"] == pytest.approx(2 / 4)  # same 4 cases
    assert s["action_agreement"] == {"labelled": 1, "agree": 1}
    assert s["per_case"]["llm_calls_median"] == 4 and s["cases_run"] == 5
