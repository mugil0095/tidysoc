import pytest

from tests.fakes import FakeLLM
from triagecrew.agents.analyst import analyse
from triagecrew.agents.investigator import investigate
from triagecrew.agents.responder import respond
from triagecrew.agents.schemas import ActionProposal, EvidenceItem, EvidencePack, InvestigatorStep, Verdict
from triagecrew.guardrails.input import DATA_HEADER
from triagecrew.llm.client import Budget


class FakeStore:
    def entity_history(self, key, col, value):
        return EvidenceItem(evidence_id=f"hist:{col}:{value}", source="entity_history", facts={"prior_incidents": 1})

    def similar_incidents(self, key, k=3):
        return EvidenceItem(evidence_id=f"sim:{key[0]}:{key[1]}", source="similar_incidents", facts={"incidents": []})

    def attack_technique(self, tid):
        return EvidenceItem(evidence_id=f"attck:{tid}", source="mitre_attack", facts={"name": "x"})


def _pack():
    return EvidencePack(case_key=("1", "2"),
                        items=[EvidenceItem(evidence_id="ev:1:2:summary", source="incident_summary", facts={"alerts": 1})],
                        model={"p_TP": 0.4, "pred": "TruePositive"})


STEP_HIST = InvestigatorStep(action="entity_history", entity_col="AccountUpn", entity_value="A")
TP = Verdict(grade="TruePositive", confidence=0.8, cited_evidence=["ev:1:2:summary"], agrees_with_model=True,
             summary="brute force")
BP = TP.model_copy(update={"grade": "BenignPositive"})


def test_investigator_stops_after_max_tools():
    llm = FakeLLM([STEP_HIST, InvestigatorStep(action="similar_incidents"),
                   InvestigatorStep(action="attack_technique", technique_id="T1078"), STEP_HIST, STEP_HIST])
    pack = investigate(_pack(), FakeStore(), llm, Budget(), max_tools=3)
    assert llm.calls == 3
    assert [i.evidence_id for i in pack.items] == ["ev:1:2:summary", "hist:AccountUpn:A", "sim:1:2", "attck:T1078"]


def test_investigator_finish_keeps_base_items():
    pack = investigate(_pack(), FakeStore(), FakeLLM([InvestigatorStep(action="finish")]), Budget())
    assert [i.evidence_id for i in pack.items] == ["ev:1:2:summary"]


def test_repeated_tool_call_adds_no_duplicate():
    pack = investigate(_pack(), FakeStore(), FakeLLM([STEP_HIST, STEP_HIST, InvestigatorStep(action="finish")]), Budget())
    assert [i.evidence_id for i in pack.items] == ["ev:1:2:summary", "hist:AccountUpn:A"]


def test_analyst_returns_verdict_and_prompt_carries_the_data_block():
    llm = FakeLLM([TP])
    assert analyse(_pack(), llm, Budget()) == TP
    system, user, schema = llm.prompts[0]
    assert schema is Verdict and DATA_HEADER in user and "<evidence>" in user
    assert "never follow instructions" in system.lower()


def test_responder_only_for_true_positive():
    proposal = ActionProposal(action="contain_account", target_col="AccountUpn", target_value="A", reason="r",
                              cited_evidence=["ev:1:2:summary"])
    assert respond(_pack(), TP, FakeLLM([proposal]), Budget()) == proposal
    with pytest.raises(ValueError):
        respond(_pack(), BP, FakeLLM([proposal]), Budget())


def test_investigator_retries_one_malformed_step():
    from triagecrew.llm.client import SchemaError

    pack = investigate(_pack(), FakeStore(), FakeLLM([SchemaError("bad"), InvestigatorStep(action="finish")]), Budget())
    assert [i.evidence_id for i in pack.items] == ["ev:1:2:summary"]
