"""Tests for agent_core/llm/gpt4o.py."""

from __future__ import annotations

import sys
from unittest.mock import AsyncMock, MagicMock, patch

from agent_core.state import Message


class TestGPT4oBackend:
    def _make_backend(self, mock_client: AsyncMock):
        mock_openai = MagicMock()
        mock_openai.AsyncOpenAI.return_value = mock_client

        with patch.dict(sys.modules, {"openai": mock_openai}):
            from agent_core.llm.gpt4o import GPT4oBackend

            backend = GPT4oBackend(api_key="test-key")
        return backend

    def test_provider_name(self):
        backend = self._make_backend(AsyncMock())
        assert backend.provider_name == "gpt4o"

    def test_get_cost(self):
        backend = self._make_backend(AsyncMock())
        cost = backend.get_cost(1000, 500)
        expected = (1000 * 2.5 + 500 * 10.0) / 1_000_000
        assert abs(cost - expected) < 1e-10

    async def test_chat_text_response(self):
        mock_client = AsyncMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Hello"
        mock_response.choices[0].message.tool_calls = None
        mock_response.choices[0].finish_reason = "stop"
        mock_response.usage.prompt_tokens = 100
        mock_response.usage.completion_tokens = 50
        mock_response.model = "gpt-4o"
        mock_client.chat.completions.create.return_value = mock_response

        backend = self._make_backend(mock_client)
        result = await backend.chat([Message(role="user", content="Hi")])
        assert result.content == "Hello"
        assert result.input_tokens == 100

    async def test_chat_with_tool_calls(self):
        mock_client = AsyncMock()
        tc_mock = MagicMock()
        tc_mock.id = "call_1"
        tc_mock.function.name = "web_search"
        tc_mock.function.arguments = '{"query": "test"}'

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = None
        mock_response.choices[0].message.tool_calls = [tc_mock]
        mock_response.choices[0].finish_reason = "tool_calls"
        mock_response.usage.prompt_tokens = 200
        mock_response.usage.completion_tokens = 100
        mock_response.model = "gpt-4o"
        mock_client.chat.completions.create.return_value = mock_response

        backend = self._make_backend(mock_client)
        result = await backend.chat(
            [Message(role="user", content="Search")],
            tools=[{"type": "function", "function": {"name": "web_search"}}],
        )
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "web_search"
