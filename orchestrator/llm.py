import os
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass
class LLMResponse:
    content: str


@runtime_checkable
class LLM(Protocol):
    def complete(self, messages: list[dict]) -> LLMResponse: ...


class LiteLLM:
    """Thin wrapper over litellm chat completions. Model/base_url/api_key
    from env vars (OPENROUTER_*)."""

    def __init__(self, model: str | None = None):
        import litellm  # lazy
        self._litellm = litellm
        raw_model = model or os.getenv("OPENROUTER_MODEL", "anthropic/claude-sonnet-4-5")
        # litellm needs the `openrouter/` prefix to route through OpenRouter. Users may supply
        # models with or without it; we normalize to exactly one `openrouter/` prefix.
        self.model = raw_model if raw_model.startswith("openrouter/") else f"openrouter/{raw_model}"
        self.base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        self.api_key = os.getenv("OPENROUTER_API_KEY", "")

    def complete(self, messages: list[dict]) -> LLMResponse:
        resp = self._litellm.completion(
            model=self.model,
            messages=messages,
            api_key=self.api_key,
            api_base=self.base_url,
        )
        content = resp["choices"][0]["message"]["content"]
        return LLMResponse(content=content)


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
