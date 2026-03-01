"""Llama 3 (Ollama) LLM backend."""

from __future__ import annotations

import os
from typing import Any

import httpx

from agent_core.state import Message

from .base import LLMBackend, LLMResponse
from .convert import from_ollama_response, to_ollama_messages


class Llama3Backend(LLMBackend):
    def __init__(
        self,
        base_url: str | None = None,
        model: str = "llama3:8b-instruct",
    ) -> None:
        self._base_url = (
            base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
        )
        self._model = model

    @property
    def provider_name(self) -> str:
        return "llama3"

    async def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        import asyncio

        from agent_core.errors import LLMContextOverflowError

        api_messages = to_ollama_messages(messages)

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": api_messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools

        delays = [0, 2, 4, 8]
        last_exc: Exception | None = None
        for delay in delays:
            if delay:
                await asyncio.sleep(delay)
            try:
                async with httpx.AsyncClient(timeout=120.0) as client:
                    response = await client.post(
                        f"{self._base_url}/api/chat",
                        json=payload,
                    )
                    response.raise_for_status()
                    data = response.json()

                # Check for overflow error in response
                if "error" in data:
                    err_msg = str(data["error"]).lower()
                    if "context" in err_msg or "too long" in err_msg:
                        raise LLMContextOverflowError(data["error"])

                return from_ollama_response(data)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 429:
                    last_exc = exc
                    continue
                raise
        raise last_exc  # type: ignore[misc]

    def get_cost(self, input_tokens: int, output_tokens: int) -> float:
        return 0.0  # Local model, no cost
