"""One way to call an LLM: structured output, primary + backup provider, rate limit, per-case budget.

Primary: Ollama Cloud (OpenAI-compatible). Backup: the local Ollama daemon. Keys come only from
environment variables and are never logged.
"""

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import openai
from pydantic import BaseModel

# errors that mean "try the other provider"; anything else is a bug and propagates
_RETRYABLE = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,
)


class BudgetExceeded(Exception):
    pass


class LLMUnavailable(Exception):
    pass


class SchemaError(Exception):
    pass


@dataclass
class Budget:
    max_calls: int = 8
    max_tokens: int = 40_000
    max_seconds: float = 120.0
    clock: Callable[[], float] = time.monotonic
    calls: int = 0
    tokens: int = 0
    started: float = field(default=-1.0)

    def __post_init__(self) -> None:
        if self.started < 0:
            self.started = self.clock()

    def start_call(self) -> None:
        """Raises before a call that would break the budget."""
        if self.calls >= self.max_calls:
            raise BudgetExceeded(f"calls {self.calls} >= {self.max_calls}")
        if self.tokens >= self.max_tokens:
            raise BudgetExceeded(f"tokens {self.tokens} >= {self.max_tokens}")
        if self.clock() - self.started > self.max_seconds:
            raise BudgetExceeded(f"seconds > {self.max_seconds}")
        self.calls += 1

    def add_tokens(self, n: int) -> None:
        self.tokens += n


class StructuredLLM:
    def __init__(
        self,
        primary,
        backup=None,
        rpm: int = 20,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.providers = [("primary", primary), ("backup", backup)]
        self.min_interval = 60.0 / rpm
        self.clock, self.sleep = clock, sleep
        self._last: float | None = None
        self.used: str | None = None

    def _throttle(self) -> None:
        if self._last is not None:
            wait = self.min_interval - (self.clock() - self._last)
            if wait > 0:
                self.sleep(wait)
        self._last = self.clock()

    def structured(self, system: str, user: str, schema: type[BaseModel], budget: Budget) -> BaseModel:
        budget.start_call()
        self._throttle()
        last: Exception | None = None
        for name, chat in self.providers:
            if chat is None:
                continue
            try:
                out = chat.with_structured_output(schema, include_raw=True).invoke(
                    [("system", system), ("human", user)]
                )
            except _RETRYABLE as e:
                last = e
                continue
            except openai.APIStatusError as e:
                if e.status_code in (402, 403):  # provider refuses: no credits / no access -> other provider
                    last = e
                    continue
                raise
            usage = getattr(out["raw"], "usage_metadata", None) or {}
            budget.add_tokens(int(usage.get("total_tokens", 0)))
            if out.get("parsing_error") is not None or out.get("parsed") is None:
                raise SchemaError(f"{name}: {out.get('parsing_error')}")
            self.used = name
            return out["parsed"]
        raise LLMUnavailable(f"all providers failed: {type(last).__name__}")


def _ollama_key() -> str | None:
    """OLLAMA_API_KEY, else the first line of ~/.triagecrew/ollama_api_key (outside the repo).
    Never logged or printed."""
    key = os.environ.get("OLLAMA_API_KEY")
    if key:
        return key.strip()
    home = os.environ.get("USERPROFILE") or os.environ.get("HOME") or os.path.expanduser("~")
    path = os.path.join(home, ".triagecrew", "ollama_api_key")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return f.read().strip() or None
    return None


def build_llm_from_env() -> StructuredLLM:
    from langchain_openai import ChatOpenAI

    key = _ollama_key()
    primary = (
        ChatOpenAI(
            base_url=os.environ.get("OLLAMA_BASE_URL", "https://ollama.com/v1"),
            model=os.environ.get("OLLAMA_MODEL", "gpt-oss:120b"),
            api_key=key,
            timeout=60,
            max_retries=0,
        )
        if key
        else None
    )
    backup = ChatOpenAI(
        base_url=os.environ.get("OLLAMA_LOCAL_URL", "http://localhost:11434/v1"),
        model=os.environ.get("OLLAMA_LOCAL_MODEL", "qwen3:4b"),
        api_key="ollama",  # the local daemon ignores it; the client requires a value
        timeout=180,
        max_retries=0,
    )
    return StructuredLLM(primary, backup, rpm=int(os.environ.get("LLM_RPM", "20")))
