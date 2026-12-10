"""Investigator: up to `max_tools` LLM-chosen lookups added to the evidence pack."""

from triagecrew.agents import prompts
from triagecrew.agents.schemas import EvidencePack, InvestigatorStep
from triagecrew.guardrails.input import render_evidence
from triagecrew.llm.client import Budget, SchemaError


def _lookup(step: InvestigatorStep, pack: EvidencePack, store):
    if step.action == "entity_history":
        return store.entity_history(pack.case_key, step.entity_col or "", step.entity_value)
    if step.action == "similar_incidents":
        return store.similar_incidents(pack.case_key)
    return store.attack_technique(step.technique_id or "")


def investigate(pack: EvidencePack, store, llm, budget: Budget, max_tools: int = 3) -> EvidencePack:
    pack = pack.model_copy(deep=True)
    for _ in range(max_tools):
        ask = render_evidence(pack) + "\n\nNext lookup?"
        try:
            step = llm.structured(prompts.INVESTIGATOR, ask, InvestigatorStep, budget)
        except SchemaError:  # one retry, like the analyst and responder; a second failure escalates
            step = llm.structured(prompts.INVESTIGATOR, ask, InvestigatorStep, budget)
        if step.action == "finish":
            break
        item = _lookup(step, pack, store)
        if item.evidence_id not in pack.ids():
            pack.items.append(item)
    return pack
