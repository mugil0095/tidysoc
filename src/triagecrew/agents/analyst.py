"""Analyst: one structured verdict over the evidence pack."""

from triagecrew.agents import prompts
from triagecrew.agents.schemas import EvidencePack, Verdict
from triagecrew.guardrails.input import render_evidence
from triagecrew.llm.client import Budget


def analyse(pack: EvidencePack, llm, budget: Budget) -> Verdict:
    return llm.structured(prompts.ANALYST, render_evidence(pack) + "\n\nGrade this incident.", Verdict, budget)
