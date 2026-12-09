"""Test doubles shared by the Phase 2 tests."""

from triagecrew.llm.client import Budget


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
