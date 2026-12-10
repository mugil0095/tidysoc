import pytest

from triagecrew.agents.schemas import ActionProposal, EvidenceItem, EvidencePack
from triagecrew.guardrails.output import PolicyViolation, check_citations, required_approvers


def _pack():
    return EvidencePack(case_key=("1", "2"), items=[
        EvidenceItem(evidence_id="ev:1:2:5", source="incident", facts={"AccountUpn": "A", "DeviceId": "D"}),
        EvidenceItem(evidence_id="ev:1:2:6", source="incident", facts={"IpAddress": "I"}),
    ])


class Blast:
    def __init__(self, devices=0, accounts=0):
        self.r = {"distinct_devices": devices, "distinct_accounts": accounts}

    def blast_radius(self, key, col, value):
        return self.r


def _p(action, col=None, value=None):
    return ActionProposal(action=action, target_col=col, target_value=value, reason="r")


def test_citations_from_another_case_are_unknown():
    assert check_citations(["ev:1:2:5", "ev:9:9:1", "made-up"], _pack()) == ["ev:9:9:1", "made-up"]
    assert check_citations(["ev:1:2:5", "ev:1:2:6"], _pack()) == []


def test_two_approvers_for_an_account_on_five_devices():
    assert required_approvers(_p("contain_account", "AccountUpn", "A"), Blast(devices=5), _pack()) == 2
    assert required_approvers(_p("contain_account", "AccountUpn", "A"), Blast(devices=4), _pack()) == 1


def test_two_approvers_for_a_device_with_five_accounts():
    assert required_approvers(_p("isolate_device", "DeviceId", "D"), Blast(accounts=5), _pack()) == 2


def test_no_action_needs_no_approver():
    assert required_approvers(_p("none"), Blast(), _pack()) == 0


@pytest.mark.parametrize("proposal", [
    _p("contain_account", "AccountUpn", "Z"),   # target not in this case's evidence
    _p("contain_account", "DeviceId", "D"),     # wrong kind of target for the action
    _p("isolate_device", None, None),           # no target
    _p("block_indicator", "Category", "x"),     # not an entity column
])
def test_bad_targets_are_policy_violations(proposal):
    with pytest.raises(PolicyViolation):
        required_approvers(proposal, Blast(), _pack())


def test_whole_lines_are_reduced_to_their_id_and_model_score_is_citable():
    pack = _pack().model_copy(update={"model": {"p_TP": 0.4}})
    cited = ["ev:1:2:5 | incident | AccountUpn=A", " model:phase1 ", "model | phase1_triage_model | p_TP=0.4"]
    assert check_citations(cited, pack) == ["model"]  # bare "model" is still not an evidence id


def test_model_citation_needs_a_model_block():
    assert check_citations(["model:phase1"], _pack()) == ["model:phase1"]


def test_target_value_none_string_does_not_match_missing_column():
    with pytest.raises(PolicyViolation):
        required_approvers(_p("isolate_device", "DeviceName", "None"), Blast(), _pack())


def test_blocking_a_widely_seen_indicator_needs_two_approvers():
    assert required_approvers(_p("block_indicator", "IpAddress", "I"), Blast(accounts=5), _pack()) == 2
    assert required_approvers(_p("block_indicator", "IpAddress", "I"), Blast(accounts=1), _pack()) == 1
