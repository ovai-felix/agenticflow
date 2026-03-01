"""Tests for agent_core/llm/convert.py."""

from __future__ import annotations

from unittest.mock import MagicMock

from agent_core.llm.convert import (
    _repair_json,
    from_anthropic_response,
    from_ollama_response,
    from_openai_response,
    to_anthropic_messages,
    to_ollama_messages,
    to_openai_messages,
)
from agent_core.state import Message, ToolCall


class TestToAnthropicMessages:
    def test_separates_system_message(self):
        messages = [
            Message(role="system", content="You are helpful"),
            Message(role="user", content="Hello"),
        ]
        system, api_msgs = to_anthropic_messages(messages)
        assert system == "You are helpful"
        assert len(api_msgs) == 1
        assert api_msgs[0]["role"] == "user"

    def test_user_message(self):
        messages = [Message(role="user", content="test")]
        system, api_msgs = to_anthropic_messages(messages)
        assert system == ""
        assert api_msgs[0]["content"] == "test"

    def test_assistant_with_tool_calls(self):
        tc = ToolCall(id="call_1", name="web_search", args={"query": "test"})
        messages = [
            Message(role="assistant", content="Let me search", tool_calls=[tc]),
        ]
        _, api_msgs = to_anthropic_messages(messages)
        content = api_msgs[0]["content"]
        assert len(content) == 2  # text block + tool_use block
        assert content[0]["type"] == "text"
        assert content[1]["type"] == "tool_use"
        assert content[1]["name"] == "web_search"

    def test_tool_result_becomes_user_message(self):
        messages = [
            Message(role="tool", content="result data", tool_call_id="call_1"),
        ]
        _, api_msgs = to_anthropic_messages(messages)
        assert api_msgs[0]["role"] == "user"
        assert api_msgs[0]["content"][0]["type"] == "tool_result"


class TestFromAnthropicResponse:
    def test_text_response(self):
        mock = MagicMock()
        mock.content = [MagicMock(type="text", text="Hello world")]
        mock.usage.input_tokens = 100
        mock.usage.output_tokens = 50
        mock.model = "claude-sonnet-4-20250514"
        mock.stop_reason = "end_turn"

        result = from_anthropic_response(mock)
        assert result.content == "Hello world"
        assert result.tool_calls == []
        assert result.input_tokens == 100

    def test_tool_use_response(self):
        text_block = MagicMock(type="text", text="I'll search")
        tool_block = MagicMock(type="tool_use", id="call_1", input={"query": "test"})
        tool_block.name = "web_search"  # 'name' is special on MagicMock, set separately
        mock = MagicMock()
        mock.content = [text_block, tool_block]
        mock.usage.input_tokens = 200
        mock.usage.output_tokens = 100
        mock.model = "claude-sonnet-4-20250514"
        mock.stop_reason = "tool_use"

        result = from_anthropic_response(mock)
        assert result.content == "I'll search"
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "web_search"


class TestToOpenAIMessages:
    def test_system_message(self):
        messages = [Message(role="system", content="sys prompt")]
        api_msgs = to_openai_messages(messages)
        assert api_msgs[0]["role"] == "system"

    def test_assistant_with_tool_calls(self):
        tc = ToolCall(id="call_1", name="web_search", args={"query": "test"})
        messages = [Message(role="assistant", content="", tool_calls=[tc])]
        api_msgs = to_openai_messages(messages)
        assert "tool_calls" in api_msgs[0]
        assert api_msgs[0]["tool_calls"][0]["function"]["name"] == "web_search"

    def test_tool_result(self):
        messages = [Message(role="tool", content="result", tool_call_id="call_1")]
        api_msgs = to_openai_messages(messages)
        assert api_msgs[0]["role"] == "tool"
        assert api_msgs[0]["tool_call_id"] == "call_1"


class TestFromOpenAIResponse:
    def test_text_response(self):
        mock = MagicMock()
        mock.choices = [MagicMock()]
        mock.choices[0].message.content = "Hello"
        mock.choices[0].message.tool_calls = None
        mock.choices[0].finish_reason = "stop"
        mock.usage.prompt_tokens = 100
        mock.usage.completion_tokens = 50
        mock.model = "gpt-4o"

        result = from_openai_response(mock)
        assert result.content == "Hello"
        assert result.tool_calls == []

    def test_tool_call_response(self):
        tc_mock = MagicMock()
        tc_mock.id = "call_1"
        tc_mock.function.name = "web_search"
        tc_mock.function.arguments = '{"query": "test"}'

        mock = MagicMock()
        mock.choices = [MagicMock()]
        mock.choices[0].message.content = None
        mock.choices[0].message.tool_calls = [tc_mock]
        mock.choices[0].finish_reason = "tool_calls"
        mock.usage.prompt_tokens = 200
        mock.usage.completion_tokens = 100
        mock.model = "gpt-4o"

        result = from_openai_response(mock)
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "web_search"
        assert result.tool_calls[0]["args"] == {"query": "test"}


class TestToOllamaMessages:
    def test_same_as_openai(self):
        messages = [Message(role="user", content="test")]
        assert to_ollama_messages(messages) == to_openai_messages(messages)


class TestFromOllamaResponse:
    def test_text_response(self):
        data = {
            "message": {"role": "assistant", "content": "Hello"},
            "prompt_eval_count": 50,
            "eval_count": 25,
            "model": "llama3:8b",
        }
        result = from_ollama_response(data)
        assert result.content == "Hello"
        assert result.input_tokens == 50
        assert result.output_tokens == 25

    def test_tool_call_response(self):
        data = {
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
        result = from_ollama_response(data)
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "web_search"


class TestRepairJson:
    def test_trailing_comma(self):
        result = _repair_json('{"key": "value",}')
        assert result == {"key": "value"}

    def test_valid_json(self):
        result = _repair_json('{"key": "value"}')
        assert result == {"key": "value"}

    def test_unfixable_json(self):
        result = _repair_json("not json at all")
        assert result == {}
