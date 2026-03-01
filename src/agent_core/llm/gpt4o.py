"""GPT-4o (OpenAI) LLM backend."""

from __future__ import annotations

import os
from typing import Any

from agent_core.state import Message

from .base import LLMBackend, LLMResponse
from .convert import from_openai_response, to_openai_messages

# Pricing per 1M tokens (gpt-4o)
_INPUT_COST_PER_M = 2.50
_OUTPUT_COST_PER_M = 10.00


class GPT4oBackend(LLMBackend):
    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o",
    ) -> None:
        import openai

        self._client = openai.AsyncOpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY", "")
        )
        self._model = model

    @property
    def provider_name(self) -> str:
        return "gpt4o"

    async def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        import asyncio

        import openai

        from agent_core.errors import LLMContextOverflowError

        api_messages = to_openai_messages(messages)

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": api_messages,
        }
        if tools:
            kwargs["tools"] = tools

        delays = [0, 2, 4, 8]
        last_exc: Exception | None = None
        for delay in delays:
            if delay:
                await asyncio.sleep(delay)
            try:
                response = await self._client.chat.completions.create(**kwargs)
                return from_openai_response(response)
            except openai.RateLimitError as exc:
                last_exc = exc
                continue
            except openai.BadRequestError as exc:
                err_msg = str(exc).lower()
                if "context_length" in err_msg or "too long" in err_msg:
                    raise LLMContextOverflowError(str(exc)) from exc
                raise
        raise last_exc  # type: ignore[misc]

    def get_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * _INPUT_COST_PER_M + output_tokens * _OUTPUT_COST_PER_M
        ) / 1_000_000
