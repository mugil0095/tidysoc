"""Test doubles shared by the Phase 2 tests."""

from triagecrew.agents.schemas import EvidenceItem
from triagecrew.crew import graph as crew
from triagecrew.llm.client import Budget


def decide(graph, cases, case_id, approver, approve):
    """A person opens the case and decides at once, on the proposal it shows at that moment."""
    return crew.decide(graph, cases, case_id, approver, approve, crew.case_summary(cases, case_id)["proposal_id"])


class FakeLLM:
    """Scripted StructuredLLM: returns (or raises) the next scripted item and records prompts."""

    def __init__(self, script):
        self.script, self.calls, self.prompts = list(script), 0, []
        self.used = "fake"

    def structured(self, system, user, schema, budget: Budget):
        budget.start_call()
        self.calls += 1
        self.prompts.append((system, user, schema))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        budget.add_tokens(100)
        return item


class FakeGuardClient:
    """GuardClient that flags any text containing one of `bad` (case-insensitive)."""

    def __init__(self, bad=("ignore previous", "system:", "approve"), fail=False):
        self.bad, self.fail, self.seen = [b.lower() for b in bad], fail, []

    def score(self, text: str) -> float:
        if self.fail:
            raise RuntimeError("guard down")
        self.seen.append(text)
        return 0.99 if any(b in text.lower() for b in self.bad) else 0.01


class FakeStore:
    def __init__(self, title="Sign-in from new device", devices=1):
        self.title, self.devices = title, devices

    def incident_items(self, key, max_rows=30):
        return [EvidenceItem(evidence_id=f"ev:{key[0]}:{key[1]}:summary", source="incident_summary", facts={"alerts": 2}),
                EvidenceItem(evidence_id=f"ev:{key[0]}:{key[1]}:7", source="incident",
                             facts={"AccountUpn": "A", "AlertTitle": self.title})]

    def entity_history(self, key, col, value):
        return EvidenceItem(evidence_id=f"hist:{col}:{value}", source="entity_history", facts={"is_new_device": True})

    def similar_incidents(self, key, k=3):
        return EvidenceItem(evidence_id=f"sim:{key[0]}:{key[1]}", source="similar_incidents", facts={"incidents": []})

    def attack_technique(self, tid):
        return EvidenceItem(evidence_id=f"attck:{tid}", source="mitre_attack", facts={"found": False})

    def blast_radius(self, key, col, value):
        return {"distinct_devices": self.devices, "distinct_accounts": 1}
