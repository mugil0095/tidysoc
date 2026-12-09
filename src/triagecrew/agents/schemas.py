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
