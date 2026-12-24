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
    kw.setdefault("retries", 0)
    return StructuredLLM(primary, backup, rpm=6000, sleep=lambda s: None, **kw)


def test_next_model_is_tried_before_the_backup():
    out_of_quota = _http_error(openai.RateLimitError, 429)
    second, local = ScriptedChat([Answer(grade="TP")]), ScriptedChat([])
    llm = _llm(ScriptedChat([out_of_quota]), local, fallbacks=[("gemini-b", second)])
    assert llm.structured("sys", "user", Answer, Budget()).grade == "TP"
    assert llm.used == "gemini-b" and local.calls == 0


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


def test_key_file_used_when_env_var_missing(tmp_path, monkeypatch):
    from triagecrew.llm.client import build_llm_from_env

    for var in ("OLLAMA_API_KEY", "GEMINI_API_KEY", "LLM_PROVIDER"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    assert build_llm_from_env().providers[0][1] is None  # no key anywhere: local backup only
    (tmp_path / ".triagecrew").mkdir()
    (tmp_path / ".triagecrew" / "ollama_api_key").write_text("  secret-123\n")
    primary = build_llm_from_env().providers[0][1]
    assert primary is not None and primary.openai_api_key.get_secret_value() == "secret-123"


@pytest.mark.parametrize("status", [402, 403, 404])  # no credits / no access / model gone
def test_backup_used_when_primary_refuses_payment_or_access(status):
    req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    refused = openai.APIStatusError("Add usage credits", response=httpx.Response(status, request=req), body=None)
    llm = _llm(ScriptedChat([refused]), ScriptedChat([Answer(grade="FP")]))
    assert llm.structured("sys", "user", Answer, Budget()).grade == "FP" and llm.used == "backup"


def test_bad_request_is_not_hidden_by_fallback():
    req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    bad = openai.BadRequestError("bad schema", response=httpx.Response(400, request=req), body=None)
    with pytest.raises(openai.BadRequestError):
        _llm(ScriptedChat([bad]), ScriptedChat([Answer(grade="FP")])).structured("sys", "user", Answer, Budget())


def _home(tmp_path, monkeypatch, **files):
    for var in ("OLLAMA_API_KEY", "GEMINI_API_KEY", "LLM_PROVIDER", "GEMINI_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".triagecrew").mkdir(exist_ok=True)
    for name, value in files.items():
        (tmp_path / ".triagecrew" / name).write_text(value)


def test_gemini_preferred_when_its_key_exists(tmp_path, monkeypatch):
    from triagecrew.llm.client import build_llm_from_env

    _home(tmp_path, monkeypatch, gemini_api_key="g-key\n", ollama_api_key="o-key")
    llm = build_llm_from_env()
    primary = llm.providers[0][1]
    assert "generativelanguage.googleapis.com" in str(primary.openai_api_base)
    assert primary.openai_api_key.get_secret_value() == "g-key"
    assert llm.label.startswith("gemini:") and "qwen3:4b" in llm.label


def test_provider_can_be_forced(tmp_path, monkeypatch):
    from triagecrew.llm.client import build_llm_from_env

    _home(tmp_path, monkeypatch, gemini_api_key="g-key", ollama_api_key="o-key")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    assert "ollama.com" in str(build_llm_from_env().providers[0][1].openai_api_base)


def test_temporary_error_is_retried_on_the_same_provider():
    slept = []
    primary = ScriptedChat([_http_error(openai.InternalServerError, 503), Answer(grade="TP")])
    backup = ScriptedChat([Answer(grade="FP")])
    llm = StructuredLLM(primary, backup, rpm=6000, retries=2, backoff=(2.0, 6.0), sleep=slept.append)
    assert llm.structured("sys", "user", Answer, Budget()).grade == "TP"
    assert llm.used == "primary" and backup.calls == 0 and slept == [2.0]
    assert llm.calls_by_provider == {"primary": 1}


def test_refusal_is_not_retried():
    req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    refused = openai.APIStatusError("Add usage credits", response=httpx.Response(402, request=req), body=None)
    primary = ScriptedChat([refused])
    llm = StructuredLLM(primary, ScriptedChat([Answer(grade="FP")]), rpm=6000, retries=2, sleep=lambda s: None)
    assert llm.structured("sys", "user", Answer, Budget()).grade == "FP" and primary.calls == 1


def test_validation_error_from_the_provider_becomes_schema_error():
    from pydantic import ValidationError

    try:
        Answer(grade=123)
    except ValidationError as e:
        err = e

    class Raising(ScriptedChat):
        def invoke(self, messages):
            self.calls += 1
            raise err

    with pytest.raises(SchemaError):
        _llm(Raising([])).structured("sys", "user", Answer, Budget())


def test_gemini_model_chain_from_env(tmp_path, monkeypatch):
    from triagecrew.llm.client import build_llm_from_env

    _home(tmp_path, monkeypatch, gemini_api_key="g-key")
    names = [chat.model_name for _, chat in build_llm_from_env().providers if chat is not None]
    assert names[0] == "gemini-3.5-flash-lite" and len(names) >= 3 and names[-1] == "qwen3:4b"
    assert not any(n.endswith("-latest") for n in names)  # an alias uses up the quota of the model it stands for
    monkeypatch.setenv("GEMINI_MODEL", "m-one, m-two")
    llm = build_llm_from_env()
    assert [c.model_name for _, c in llm.providers if c is not None] == ["m-one", "m-two", "qwen3:4b"]
    assert "m-one -> m-two" in llm.label
