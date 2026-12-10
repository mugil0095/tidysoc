"""Responder: proposes (never executes) one containment action for a TruePositive."""

from triagecrew.agents import prompts
from triagecrew.agents.schemas import ActionProposal, EvidencePack, Verdict
from triagecrew.guardrails.input import render_evidence
from triagecrew.llm.client import Budget


def respond(pack: EvidencePack, verdict: Verdict, llm, budget: Budget) -> ActionProposal:
    if verdict.grade != "TruePositive":
        raise ValueError("the responder only handles TruePositive verdicts")
    user = (render_evidence(pack) + f"\n\nAnalyst verdict: {verdict.grade} ({verdict.confidence:.2f}). "
            "Propose one containment action or none.")
    return llm.structured(prompts.RESPONDER, user, ActionProposal, budget)
