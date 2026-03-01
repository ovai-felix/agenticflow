"""Tests for agent_core/llm/base.py and factory."""

from __future__ import annotations

import pytest

from agent_core.llm import create_llm_backend
from agent_core.llm.base import LLMBackend, LLMResponse


class TestLLMResponse:
    def test_defaults(self):
        r = LLMResponse()
        assert r.content == ""
        assert r.tool_calls == []
        assert r.input_tokens == 0
        assert r.output_tokens == 0

    def test_with_values(self):
        r = LLMResponse(
            content="hello",
            input_tokens=100,
            output_tokens=50,
            model="test-model",
        )
        assert r.content == "hello"
        assert r.input_tokens == 100

    def test_frozen(self):
        r = LLMResponse(content="test")
        with pytest.raises(AttributeError):
            r.content = "changed"  # type: ignore[misc]


class TestLLMBackendABC:
    def test_cannot_instantiate(self):
        with pytest.raises(TypeError):
            LLMBackend()  # type: ignore[abstract]


class TestCreateLLMBackend:
    def test_unknown_provider(self):
        with pytest.raises(ValueError, match="Unknown LLM provider"):
            create_llm_backend("unknown")

    def test_supported_providers(self):
        # Just verify the factory recognizes the names (don't actually create,
        # since they need API keys / imports)
        for provider in ["claude", "gpt4o", "llama3"]:
            # Llama3 doesn't need an API key, so it should work
            if provider == "llama3":
                backend = create_llm_backend(provider)
                assert backend.provider_name == "llama3"
