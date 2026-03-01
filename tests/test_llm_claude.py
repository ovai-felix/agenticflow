"""Tests for agent_core/llm/claude.py."""

from __future__ import annotations

import sys
from unittest.mock import AsyncMock, MagicMock, patch

from agent_core.state import Message


class TestClaudeBackend:
    def _make_backend(self, mock_client: AsyncMock):
        """Create a ClaudeBackend with a mocked anthropic client."""
        mock_anthropic = MagicMock()
        mock_anthropic.AsyncAnthropic.return_value = mock_client

        with patch.dict(sys.modules, {"anthropic": mock_anthropic}):
            from agent_core.llm.claude import ClaudeBackend

            backend = ClaudeBackend(api_key="test-key")
        return backend

    def test_provider_name(self):
        backend = self._make_backend(AsyncMock())
        assert backend.provider_name == "claude"

    def test_get_cost(self):
        backend = self._make_backend(AsyncMock())
        cost = backend.get_cost(1000, 500)
        expected = (1000 * 3.0 + 500 * 15.0) / 1_000_000
        assert abs(cost - expected) < 1e-10

    async def test_chat_text_response(self):
        mock_client = AsyncMock()
        text_block = MagicMock(type="text", text="Hello world")
        mock_response = MagicMock()
        mock_response.content = [text_block]
        mock_response.usage.input_tokens = 100
        mock_response.usage.output_tokens = 50
        mock_response.model = "claude-sonnet-4-20250514"
        mock_response.stop_reason = "end_turn"
        mock_client.messages.create.return_value = mock_response

        backend = self._make_backend(mock_client)
        result = await backend.chat([Message(role="user", content="Hi")])
        assert result.content == "Hello world"
        assert result.input_tokens == 100

    async def test_chat_with_tools(self):
        mock_client = AsyncMock()
        tool_block = MagicMock(type="tool_use", id="call_1", input={"query": "test"})
        tool_block.name = "web_search"
        mock_response = MagicMock()
        mock_response.content = [tool_block]
        mock_response.usage.input_tokens = 200
        mock_response.usage.output_tokens = 100
        mock_response.model = "claude-sonnet-4-20250514"
        mock_response.stop_reason = "tool_use"
        mock_client.messages.create.return_value = mock_response

        backend = self._make_backend(mock_client)
        tools = [{"name": "web_search", "description": "Search", "input_schema": {}}]
        result = await backend.chat(
            [Message(role="user", content="Search for X")], tools=tools
        )
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "web_search"
