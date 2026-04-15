"""Verify LiteLLM forwards extra_body / extra_headers from env vars.

Critical for vLLM-served models with thinking mode (Kimi K2.5, MiniMax-M2.5):
without chat_template_kwargs.thinking=false, the model emits <think>...</think>
tokens that waste budget and may pollute downstream JSON parsing.
"""
import json

import pytest

from orchestrator.llm import LiteLLM


class _RecorderLiteLLM:
    """Stand-in for the real litellm module. Records kwargs each call."""

    def __init__(self):
        self.suppress_debug_info = False  # lets LiteLLM.__init__ set it
        self.last_kwargs: dict | None = None

    def completion(self, **kwargs):
        self.last_kwargs = kwargs
        return {"choices": [{"message": {"content": "ok"}}]}


@pytest.fixture
def patch_litellm(monkeypatch):
    """Swap the real litellm import inside LiteLLM.__init__ with a recorder."""
    rec = _RecorderLiteLLM()
    real_import = __import__

    def fake_import(name, *a, **kw):
        if name == "litellm":
            return rec
        return real_import(name, *a, **kw)

    monkeypatch.setattr("builtins.__import__", fake_import)
    return rec


def test_extra_body_from_env_forwarded(monkeypatch, patch_litellm):
    monkeypatch.setenv("LLM_EXTRA_BODY", '{"chat_template_kwargs":{"thinking":false}}')
    monkeypatch.setenv("LLM_MODEL", "MiniMax-M2.5")
    monkeypatch.delenv("LLM_EXTRA_HEADERS", raising=False)

    client = LiteLLM()
    client.complete([{"role": "user", "content": "hi"}])

    assert patch_litellm.last_kwargs is not None
    assert patch_litellm.last_kwargs.get("extra_body") == {
        "chat_template_kwargs": {"thinking": False}
    }
    assert "extra_headers" not in patch_litellm.last_kwargs


def test_extra_headers_from_env_forwarded(monkeypatch, patch_litellm):
    monkeypatch.setenv("LLM_EXTRA_HEADERS", '{"X-Custom":"value"}')
    monkeypatch.setenv("LLM_MODEL", "test")
    monkeypatch.delenv("LLM_EXTRA_BODY", raising=False)

    client = LiteLLM()
    client.complete([{"role": "user", "content": "hi"}])

    assert patch_litellm.last_kwargs.get("extra_headers") == {"X-Custom": "value"}


def test_no_extra_body_by_default(monkeypatch, patch_litellm):
    monkeypatch.delenv("LLM_EXTRA_BODY", raising=False)
    monkeypatch.delenv("LLM_EXTRA_HEADERS", raising=False)
    monkeypatch.setenv("LLM_MODEL", "test")

    client = LiteLLM()
    client.complete([{"role": "user", "content": "hi"}])

    assert "extra_body" not in patch_litellm.last_kwargs
    assert "extra_headers" not in patch_litellm.last_kwargs


def test_malformed_extra_body_raises(monkeypatch, patch_litellm):
    monkeypatch.setenv("LLM_EXTRA_BODY", "this is not json")
    monkeypatch.setenv("LLM_MODEL", "test")

    with pytest.raises(json.JSONDecodeError):
        LiteLLM()
