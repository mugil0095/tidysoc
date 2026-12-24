"""One way to call an LLM: structured output, primary + backup provider, rate limit, per-case budget.

Primary: Ollama Cloud (OpenAI-compatible). Backup: the local Ollama daemon. Keys come only from
environment variables and are never logged.
"""

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import openai
from pydantic import BaseModel, ValidationError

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
        fallbacks: list[tuple[str, object]] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        retries: int = 2,
        backoff: tuple[float, ...] = (2.0, 6.0),
    ):
        # tried in order: primary, then each fallback (e.g. other free models, each with its own quota), then backup
        self.providers = [("primary", primary), *(fallbacks or []), ("backup", backup)]
        self.min_interval = 60.0 / rpm
        self.clock, self.sleep = clock, sleep
        self.retries, self.backoff = retries, backoff
        self._last: float | None = None
        self.used: str | None = None
        self.calls_by_provider: dict[str, int] = {}
        self.label = "custom"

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
            out = None
            for attempt in range(self.retries + 1):
                try:
                    out = chat.with_structured_output(schema, include_raw=True).invoke(
                        [("system", system), ("human", user)]
                    )
                    break
                except _RETRYABLE as e:  # temporary: retry the same provider, then move on
                    last = e
                    if attempt < self.retries:
                        self.sleep(self.backoff[min(attempt, len(self.backoff) - 1)])
                except ValidationError as e:  # the provider's output broke the schema
                    raise SchemaError(f"{name}: {e.error_count()} validation error(s)") from e
                except openai.APIStatusError as e:
                    if e.status_code in (402, 403, 404):  # no credits / no access / model gone: next provider
                        last = e
                        break
                    raise
            if out is None:
                continue
            self.calls_by_provider[name] = self.calls_by_provider.get(name, 0) + 1
            usage = getattr(out["raw"], "usage_metadata", None) or {}
            budget.add_tokens(int(usage.get("total_tokens", 0)))
            if out.get("parsing_error") is not None or out.get("parsed") is None:
                raise SchemaError(f"{name}: {out.get('parsing_error')}")
            self.used = name
            return out["parsed"]
        raise LLMUnavailable(f"all providers failed: {type(last).__name__}")


def _secret(env_var: str, filename: str) -> str | None:
    """The env var, else the first line of ~/.triagecrew/<filename> (outside the repo).
    Never logged or printed."""
    key = os.environ.get(env_var)
    if key:
        return key.strip()
    home = os.environ.get("USERPROFILE") or os.environ.get("HOME") or os.path.expanduser("~")
    path = os.path.join(home, ".triagecrew", filename)
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return f.read().strip() or None
    return None


def _ollama_key() -> str | None:
    return _secret("OLLAMA_API_KEY", "ollama_api_key")


def _gemini_key() -> str | None:
    return _secret("GEMINI_API_KEY", "gemini_api_key")


GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
# free-tier models tried in turn, each with its own daily quota (Flash-Lite family: 500 requests/day each). No "-latest"
# names: they stand for a model that may be here already, share its quota, and Google can point them at an untested one
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite,gemini-3.1-flash-lite"


def build_llm_from_env() -> StructuredLLM:
    """Primary: Google Gemini (free tier) if its key exists, else Ollama Cloud if its key exists
    (LLM_PROVIDER=gemini|ollama forces one). Backup: the local Ollama model on the GPU."""
    from langchain_openai import ChatOpenAI

    gemini, ollama = _gemini_key(), _ollama_key()
    provider = os.environ.get("LLM_PROVIDER") or ("gemini" if gemini else "ollama")
    primary, fallbacks, label, rpm = None, [], "none", 20
    if provider == "gemini" and gemini:
        models = [m.strip() for m in (os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).split(",") if m.strip()]
        chats = [ChatOpenAI(base_url=GEMINI_URL, model=m, api_key=gemini, timeout=90, max_retries=0) for m in models]
        primary, fallbacks = chats[0], list(zip(models[1:], chats[1:], strict=True))
        label, rpm = f"gemini:{' -> '.join(models)} (Google AI Studio free tier)", 8  # free tier allows ~10/min
    elif provider == "ollama" and ollama:
        model = os.environ.get("OLLAMA_MODEL", "gpt-oss:120b")
        primary = ChatOpenAI(base_url=os.environ.get("OLLAMA_BASE_URL", "https://ollama.com/v1"),
                             model=model, api_key=ollama, timeout=60, max_retries=0)
        label = f"ollama-cloud:{model}"
    local = os.environ.get("OLLAMA_LOCAL_MODEL", "qwen3:4b")
    backup = ChatOpenAI(
        base_url=os.environ.get("OLLAMA_LOCAL_URL", "http://localhost:11434/v1"),
        model=local,
        api_key="ollama",  # the local daemon ignores it; the client requires a value
        timeout=180,
        max_retries=0,
    )
    llm = StructuredLLM(primary, backup, rpm=int(os.environ.get("LLM_RPM", rpm)), fallbacks=fallbacks)
    llm.label = f"{label}; backup local {local}"
    return llm
