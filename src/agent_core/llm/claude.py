"""Claude (Anthropic) LLM backend."""

from __future__ import annotations

import os
from typing import Any

from agent_core.state import Message

from .base import LLMBackend, LLMResponse
from .convert import from_anthropic_response, to_anthropic_messages

# Pricing per 1M tokens (claude-sonnet-4-20250514)
_INPUT_COST_PER_M = 3.00
_OUTPUT_COST_PER_M = 15.00


class ClaudeBackend(LLMBackend):
    def __init__(
        self,
        api_key: str | None = None,
        model: str = "claude-sonnet-4-20250514",
    ) -> None:
        import anthropic

        self._client = anthropic.AsyncAnthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        )
        self._model = model

    @property
    def provider_name(self) -> str:
        return "claude"

    async def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        import asyncio

        import anthropic

        from agent_core.errors import LLMContextOverflowError

        system_text, api_messages = to_anthropic_messages(messages)

        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": 4096,
            "messages": api_messages,
        }
        if system_text:
            kwargs["system"] = system_text
        if tools:
            kwargs["tools"] = tools

        delays = [0, 2, 4, 8]
        last_exc: Exception | None = None
        for delay in delays:
            if delay:
                await asyncio.sleep(delay)
            try:
                response = await self._client.messages.create(**kwargs)
                return from_anthropic_response(response)
            except anthropic.RateLimitError as exc:
                last_exc = exc
                continue
            except anthropic.BadRequestError as exc:
                err_msg = str(exc).lower()
                if "context" in err_msg or "too long" in err_msg:
                    raise LLMContextOverflowError(str(exc)) from exc
                raise
        raise last_exc  # type: ignore[misc]

    def get_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * _INPUT_COST_PER_M + output_tokens * _OUTPUT_COST_PER_M
        ) / 1_000_000
