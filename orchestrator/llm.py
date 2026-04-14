import os
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass
class LLMResponse:
    content: str


@runtime_checkable
class LLM(Protocol):
    def complete(self, messages: list[dict]) -> LLMResponse: ...


_KNOWN_PROVIDER_PREFIXES = (
    "openai/", "anthropic/", "openrouter/", "azure/", "gemini/",
    "mistral/", "groq/", "together_ai/", "bedrock/", "vertex_ai/",
)


class LiteLLM:
    """Thin wrapper over litellm chat completions, configured via env vars.

    Reads (in priority order):
      * model:   LLM_MODEL | OPENROUTER_MODEL
      * api_key: OPENAI_API_KEY | OPENROUTER_API_KEY | LLM_API
      * base_url: OPENAI_API_BASE | OPENROUTER_BASE_URL
      * optional: LLM_MAX_TOKENS, LLM_TEMPERATURE, LLM_TIMEOUT

    For litellm routing, the model name is auto-prefixed with `openai/` when it
    has no provider prefix — this is correct for any OpenAI-compatible endpoint
    (OpenRouter, Azure, local proxies) once `api_base` is set.
    """

    def __init__(self, model: str | None = None):
        import litellm  # lazy
        self._litellm = litellm

        raw_model = model or os.getenv("LLM_MODEL") or os.getenv("OPENROUTER_MODEL") or "anthropic/claude-sonnet-4-5"
        self.model = raw_model if raw_model.startswith(_KNOWN_PROVIDER_PREFIXES) else f"openai/{raw_model}"

        self.api_key = (
            os.getenv("OPENAI_API_KEY")
            or os.getenv("OPENROUTER_API_KEY")
            or os.getenv("LLM_API")
            or ""
        )
        self.base_url = (
            os.getenv("OPENAI_API_BASE")
            or os.getenv("OPENROUTER_BASE_URL")
            or "https://openrouter.ai/api/v1"
        )

        self.max_tokens = _int_env("LLM_MAX_TOKENS")
        self.temperature = _float_env("LLM_TEMPERATURE")
        self.timeout = _float_env("LLM_TIMEOUT")

    def complete(self, messages: list[dict]) -> LLMResponse:
        kwargs = {
            "model": self.model,
            "messages": messages,
            "api_key": self.api_key,
            "api_base": self.base_url,
        }
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.timeout is not None:
            kwargs["timeout"] = self.timeout

        resp = self._litellm.completion(**kwargs)
        content = resp["choices"][0]["message"]["content"]
        return LLMResponse(content=content)


def _int_env(name: str) -> int | None:
    v = os.getenv(name)
    return int(v) if v not in (None, "") else None


def _float_env(name: str) -> float | None:
    v = os.getenv(name)
    return float(v) if v not in (None, "") else None


class FakeLLM:
    """Scripted LLM for tests. Each `complete()` call pops the next scripted
    response. Raises if the script is exhausted."""

    def __init__(self, script: list[str]):
        self._script = list(script)
        self.calls: list[list[dict]] = []

    def complete(self, messages: list[dict]) -> LLMResponse:
        self.calls.append(messages)
        if not self._script:
            raise AssertionError("FakeLLM script exhausted")
        return LLMResponse(content=self._script.pop(0))
