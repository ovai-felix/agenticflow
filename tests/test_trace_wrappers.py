"""Tests for agent_trace.wrappers — traced_node decorator."""

from __future__ import annotations

from agent_trace.context import clear_current_trace, set_current_trace
from agent_trace.models import TraceRecord
from agent_trace.wrappers import traced_node


class TestTracedNode:
    async def test_captures_span(self):
        """traced_node records a span with correct name and timing."""

        async def fake_node(state):
            return {"status": "done", "total_tokens": 150, "total_cost": 0.003}

        trace = TraceRecord(query="test")
        token = set_current_trace(trace)
        try:
            wrapped = traced_node("planner", fake_node)
            state = {"messages": [], "total_tokens": 0, "total_cost": 0.0, "llm_provider": "claude"}
            result = await wrapped(state)

            assert result["status"] == "done"
            assert len(trace.spans) == 1
            span = trace.spans[0]
            assert span.name == "planner"
            assert span.node == "planner"
            assert span.llm_provider == "claude"
            assert span.latency_ms > 0
            assert span.tokens_in == 75  # 150 // 2
            assert span.tokens_out == 75  # 150 - 75
            assert span.cost_usd == 0.003
        finally:
            clear_current_trace(token)

    async def test_no_trace_passes_through(self):
        """Without active trace, function runs normally."""

        async def fake_node(state):
            return {"status": "done"}

        wrapped = traced_node("planner", fake_node)
        result = await wrapped({})
        assert result["status"] == "done"

    async def test_handles_exception(self):
        """traced_node records error span on exception."""

        async def failing_node(state):
            raise RuntimeError("node failed")

        trace = TraceRecord(query="test")
        token = set_current_trace(trace)
        try:
            wrapped = traced_node("executor", failing_node)
            try:
                await wrapped({"messages": [], "llm_provider": "claude"})
            except RuntimeError:
                pass

            assert len(trace.spans) == 1
            assert trace.spans[0].success is False
            assert trace.spans[0].error == "node failed"
        finally:
            clear_current_trace(token)

    async def test_preserves_function_name(self):
        async def my_special_node(state):
            return {}

        wrapped = traced_node("test", my_special_node)
        assert wrapped.__name__ == "my_special_node"

    async def test_no_token_delta_when_not_in_result(self):
        """If result doesn't have total_tokens, span tokens stay at 0."""

        async def simple_node(state):
            return {"status": "done"}

        trace = TraceRecord(query="test")
        token = set_current_trace(trace)
        try:
            wrapped = traced_node("clarify", simple_node)
            await wrapped({"messages": [], "llm_provider": "claude"})

            assert trace.spans[0].tokens_in == 0
            assert trace.spans[0].tokens_out == 0
        finally:
            clear_current_trace(token)
