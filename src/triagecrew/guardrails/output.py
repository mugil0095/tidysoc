"""Output guardrails: run on what the agents produced, before anything reaches a human or acts.

- Citations must be evidence IDs that exist in this case's own pack.
- An action must target an entity of the right kind that appears in the evidence, and its
  approver count depends on blast radius. GUIDE has no admin flag, so "high blast radius" is a
  measured proxy: an account seen on >= 5 devices, or a device seen with >= 5 accounts.
"""

from triagecrew.agents.schemas import ActionProposal, EvidencePack
from triagecrew.data.columns import ACCOUNT_COLS, DEVICE_COLS

TARGETS = {
    "contain_account": set(ACCOUNT_COLS),
    "isolate_device": set(DEVICE_COLS),
    "block_indicator": {"IpAddress", "Url", "Sha256", "FileName"},
}
HIGH_BLAST = 5


class PolicyViolation(Exception):
    pass


def check_citations(cited: list[str], pack: EvidencePack) -> list[str]:
    """Returns the cited IDs that are not in this pack (empty list = all valid)."""
    known = pack.ids() | ({"model:phase1"} if pack.model else set())
    ids = [c.split("|", 1)[0].strip().strip("'\"[]") for c in cited]  # a pasted line counts by its id
    return [i for i in ids if i not in known]


def required_approvers(proposal: ActionProposal, store, pack: EvidencePack) -> int:
    if proposal.action == "none":
        return 0
    col, value = proposal.target_col, proposal.target_value
    if col not in TARGETS[proposal.action] or value is None:
        raise PolicyViolation(f"{proposal.action} cannot target {col!r}")
    if not any(i.facts.get(col) is not None and str(i.facts[col]) == str(value) for i in pack.items):
        raise PolicyViolation(f"target {col}={value} is not in this case's evidence")
    blast = store.blast_radius(pack.case_key, col, value)
    if col in ACCOUNT_COLS and blast["distinct_devices"] >= HIGH_BLAST:
        return 2
    if col in DEVICE_COLS and blast["distinct_accounts"] >= HIGH_BLAST:
        return 2
    if col in TARGETS["block_indicator"] and max(blast["distinct_accounts"], blast["distinct_devices"]) >= HIGH_BLAST:
        return 2  # blocking an indicator seen across many accounts or devices is broad
    return 1
