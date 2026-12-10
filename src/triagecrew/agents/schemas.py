"""Typed data passed between tools, agents and guardrails."""

from typing import Literal

from pydantic import BaseModel, Field

Grade = Literal["TruePositive", "BenignPositive", "FalsePositive"]


class EvidenceItem(BaseModel):
    evidence_id: str
    source: str
    facts: dict


class EvidencePack(BaseModel):
    case_key: tuple[str, str]  # (OrgId, IncidentId) as strings
    items: list[EvidenceItem]
    model: dict = Field(default_factory=dict)  # Phase 1 score: p_TP, p_BP, p_FP, pred, top_features

    def ids(self) -> set[str]:
        return {i.evidence_id for i in self.items}


class InvestigatorStep(BaseModel):
    action: Literal["entity_history", "similar_incidents", "attack_technique", "finish"]
    entity_col: str | None = None
    entity_value: str | None = None
    technique_id: str | None = None
    why: str = Field(default="", max_length=1000)


class Verdict(BaseModel):
    grade: Grade
    confidence: float = Field(ge=0.0, le=1.0)
    cited_evidence: list[str] = Field(min_length=1)
    attack_techniques: list[str] = Field(default_factory=list)
    agrees_with_model: bool
    summary: str = Field(max_length=600)


class ActionProposal(BaseModel):
    action: Literal["contain_account", "isolate_device", "block_indicator", "none"]
    target_col: str | None = None
    target_value: str | None = None
    reason: str = Field(max_length=600)
    cited_evidence: list[str] = Field(default_factory=list)
