"""Tests for agent_core/llm/llama3.py."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

from agent_core.llm.llama3 import Llama3Backend
from agent_core.state import Message


class TestLlama3Backend:
    def test_provider_name(self):
        backend = Llama3Backend()
        assert backend.provider_name == "llama3"

    def test_get_cost_always_zero(self):
        backend = Llama3Backend()
        assert backend.get_cost(10000, 5000) == 0.0

    async def test_chat_text_response(self):
        response_data = {
            "message": {"role": "assistant", "content": "Hello"},
            "prompt_eval_count": 50,
            "eval_count": 25,
            "model": "llama3:8b",
        }

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = response_data

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_response

        with patch("agent_core.llm.llama3.httpx.AsyncClient") as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            mock_cls.return_value.__aexit__.return_value = None

            backend = Llama3Backend()
            result = await backend.chat([Message(role="user", content="Hi")])
            assert result.content == "Hello"
            assert result.input_tokens == 50
            assert result.output_tokens == 25

    async def test_chat_with_tool_calls(self):
        response_data = {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "web_search",
                            "arguments": {"query": "test"},
                        }
                    }
                ],
            },
            "prompt_eval_count": 100,
            "eval_count": 50,
            "model": "llama3:8b",
        }

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = response_data

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_response

        with patch("agent_core.llm.llama3.httpx.AsyncClient") as mock_cls:
            mock_cls.return_value.__aenter__.return_value = mock_client
            mock_cls.return_value.__aexit__.return_value = None

            backend = Llama3Backend()
            result = await backend.chat(
                [Message(role="user", content="Search")],
                tools=[{"type": "function", "function": {"name": "web_search"}}],
            )
            assert len(result.tool_calls) == 1
            assert result.tool_calls[0]["name"] == "web_search"
