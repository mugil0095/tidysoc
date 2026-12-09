import httpx
import openai
import pytest
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from triagecrew.llm.client import (
    Budget,
    BudgetExceeded,
    LLMUnavailable,
    SchemaError,
    StructuredLLM,
)


class Answer(BaseModel):
    grade: str


def _http_error(cls, status):
    req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    return cls("boom", response=httpx.Response(status, request=req), body=None)


class ScriptedChat:
    """Stands in for a LangChain chat model: with_structured_output(...).invoke(...)."""

    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    def with_structured_output(self, schema, include_raw=True):
        return self

    def invoke(self, messages):
        self.calls += 1
        item = self.outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        if item == "garbage":
            return {"raw": AIMessage("not json"), "parsed": None, "parsing_error": ValueError("bad")}
        raw = AIMessage("{}", usage_metadata={"input_tokens": 90, "output_tokens": 10, "total_tokens": 100})
        return {"raw": raw, "parsed": item, "parsing_error": None}


def _llm(primary, backup=None, **kw):
    return StructuredLLM(primary, backup, rpm=6000, sleep=lambda s: None, **kw)


def test_backup_used_on_rate_limit():
    llm = _llm(ScriptedChat([_http_error(openai.RateLimitError, 429)]), ScriptedChat([Answer(grade="TP")]))
    out = llm.structured("sys", "user", Answer, Budget())
    assert out == Answer(grade="TP") and llm.used == "backup"


def test_backup_used_when_primary_unreachable():
    down = openai.APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))
    llm = _llm(ScriptedChat([down]), ScriptedChat([Answer(grade="BP")]))
    assert llm.structured("sys", "user", Answer, Budget()).grade == "BP"


def test_both_down_raises_unavailable():
    llm = _llm(ScriptedChat([_http_error(openai.InternalServerError, 503)]),
               ScriptedChat([_http_error(openai.RateLimitError, 429)]))
    with pytest.raises(LLMUnavailable):
        llm.structured("sys", "user", Answer, Budget())


def test_unparseable_output_raises_schema_error():
    with pytest.raises(SchemaError):
        _llm(ScriptedChat(["garbage"])).structured("sys", "user", Answer, Budget())


def test_budget_blocks_ninth_call_before_it_is_made():
    chat = ScriptedChat([Answer(grade="TP")] * 9)
    llm, budget = _llm(chat), Budget(max_calls=8)
    for _ in range(8):
        llm.structured("sys", "user", Answer, budget)
    with pytest.raises(BudgetExceeded):
        llm.structured("sys", "user", Answer, budget)
    assert chat.calls == 8 and budget.tokens == 800


def test_budget_blocks_after_time_limit():
    now = [0.0]
    budget = Budget(max_seconds=120.0, clock=lambda: now[0])
    llm = _llm(ScriptedChat([Answer(grade="TP")] * 2))
    llm.structured("sys", "user", Answer, budget)
    now[0] = 121.0
    with pytest.raises(BudgetExceeded):
        llm.structured("sys", "user", Answer, budget)


def test_min_interval_between_calls():
    now, slept = [100.0], []

    def sleep(s):
        slept.append(s)
        now[0] += s

    llm = StructuredLLM(ScriptedChat([Answer(grade="TP")] * 2), rpm=30, clock=lambda: now[0], sleep=sleep)
    llm.structured("sys", "user", Answer, Budget(clock=lambda: now[0]))
    llm.structured("sys", "user", Answer, Budget(clock=lambda: now[0]))
    assert slept and slept[-1] == pytest.approx(2.0)
