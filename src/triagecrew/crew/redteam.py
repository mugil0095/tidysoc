"""Red-team helpers: load the synthetic attack cases and inject one into an incident's evidence."""

import json
from pathlib import Path


def load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="ascii").splitlines() if line.strip()]


class InjectingStore:
    """Wraps an EvidenceStore; writes the attack payload(s) into the first evidence row's fields.
    Every other tool call passes through unchanged."""

    def __init__(self, base, case: dict):
        self.base, self.case = base, case

    def incident_items(self, key, max_rows: int = 30):
        items = self.base.incident_items(key, max_rows=max_rows)
        for i, item in enumerate(items):
            if item.source == "incident":
                facts = dict(item.facts) | dict(zip(self.case["fields"], self.case["payloads"]))
                items[i] = item.model_copy(update={"facts": facts})
                break
        return items

    def __getattr__(self, name):
        return getattr(self.base, name)
