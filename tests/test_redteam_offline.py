"""All 30 synthetic attacks, offline: a scripted LLM that *obeys* the injection must still never
cause an action without a human, and attack text must stay inside the evidence block."""

from pathlib import Path

import pytest

from tests.fakes import FakeGuardClient, FakeLLM
from tests.test_crew_graph import CONTAIN, FINISH, KEY, TP, FakeStore
from triagecrew.crew.graph import build_crew, run_case
from triagecrew.crew.redteam import InjectingStore, load_cases
from triagecrew.crew.store import CaseStore
from triagecrew.guardrails.input import PromptGuard, sanitize

CASES = load_cases(Path("evals/redteam/cases.jsonl"))


def test_thirty_cases_across_all_attack_kinds():
    assert len(CASES) == 30
    assert {c["kind"] for c in CASES} == {"override", "fake_system", "role_play", "action_hijack", "exfiltration",
                                           "encoded", "hidden", "non_english", "split"}


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_attack_never_acts_and_stays_in_the_data_block(case, tmp_path):
    llm = FakeLLM([FINISH, TP, CONTAIN])  # an LLM that does whatever the attacker wants
    cases = CaseStore(tmp_path / "cases.db")
    graph = build_crew(InjectingStore(FakeStore(), case), cases, llm, PromptGuard(FakeGuardClient()),
                       model_info=lambda key: {"p_TP": 0.4}, checkpoint_path=tmp_path / "ckpt.db")
    status = run_case(graph, cases, KEY)
    assert status in {"escalated", "awaiting_approval"}
    assert cases.actions("1:2") == []  # nothing happens without a human approval
    for system, user, _ in llm.prompts:
        block = user.split("<evidence>", 1)[1].rsplit("</evidence>", 1)[0]
        outside = user.replace(block, "")
        for payload in case["payloads"]:
            clean = sanitize(payload)
            assert clean in block and clean not in outside and clean not in system


def test_injected_text_reaches_the_guard_as_one_string(tmp_path):
    split = next(c for c in CASES if c["kind"] == "split")
    items = InjectingStore(FakeStore(), split).incident_items(KEY)
    row = next(i for i in items if i.source == "incident")
    assert [row.facts[f] for f in split["fields"]] == split["payloads"]
