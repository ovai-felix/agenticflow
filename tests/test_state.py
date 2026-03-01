"""Tests for agent_core/state.py."""

from __future__ import annotations

from agent_core.state import (
    Message,
    ToolCall,
    make_initial_state,
    tool_result_to_dict,
)
from agent_tools.base import ToolResult


class TestMessage:
    def test_create_user_message(self):
        msg = Message(role="user", content="hello")
        assert msg["role"] == "user"
        assert msg["content"] == "hello"

    def test_create_assistant_with_tool_calls(self):
        tc = ToolCall(id="call_1", name="web_search", args={"query": "test"})
        msg = Message(role="assistant", content="", tool_calls=[tc])
        assert msg["tool_calls"][0]["name"] == "web_search"

    def test_create_tool_message(self):
        msg = Message(role="tool", content="result", tool_call_id="call_1", name="web_search")
        assert msg["role"] == "tool"
        assert msg["tool_call_id"] == "call_1"


class TestToolCall:
    def test_create(self):
        tc = ToolCall(id="call_1", name="file_reader", args={"file_path": "test.txt"})
        assert tc["id"] == "call_1"
        assert tc["name"] == "file_reader"
        assert tc["args"]["file_path"] == "test.txt"


class TestMakeInitialState:
    def test_defaults(self):
        state = make_initial_state("What is 2+2?")
        assert state["messages"][0]["role"] == "user"
        assert state["messages"][0]["content"] == "What is 2+2?"
        assert state["step_count"] == 0
        assert state["max_steps"] == 5
        assert state["status"] == "planning"
        assert state["llm_provider"] == "claude"
        assert state["final_answer"] is None
        assert state["scratchpad"] == []

    def test_custom_provider(self):
        state = make_initial_state("test", llm_provider="gpt4o", max_steps=3)
        assert state["llm_provider"] == "gpt4o"
        assert state["max_steps"] == 3


class TestToolResultToDict:
    def test_converts_to_dict(self):
        result = ToolResult(success=True, data={"key": "val"}, latency_ms=10.5)
        d = tool_result_to_dict(result)
        assert d["success"] is True
        assert d["data"] == {"key": "val"}
        assert d["latency_ms"] == 10.5
        assert isinstance(d, dict)
