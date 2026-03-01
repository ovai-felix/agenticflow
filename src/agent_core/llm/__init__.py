"""LLM backend abstraction layer."""

from __future__ import annotations

from typing import Any

from .base import LLMBackend, LLMResponse
from .claude import ClaudeBackend
from .gpt4o import GPT4oBackend
from .llama3 import Llama3Backend

__all__ = [
    "LLMBackend",
    "LLMResponse",
    "ClaudeBackend",
    "GPT4oBackend",
    "Llama3Backend",
    "create_llm_backend",
]

_BACKENDS: dict[str, type[LLMBackend]] = {
    "claude": ClaudeBackend,
    "gpt4o": GPT4oBackend,
    "llama3": Llama3Backend,
}


def create_llm_backend(provider: str, **kwargs: Any) -> LLMBackend:
    """Factory function to create an LLM backend by provider name."""
    backend_cls = _BACKENDS.get(provider)
    if backend_cls is None:
        raise ValueError(
            f"Unknown LLM provider: {provider!r}. Supported: {list(_BACKENDS)}"
        )
    return backend_cls(**kwargs)
