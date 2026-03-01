"""Tests for agent_trace.collector — TraceCollector span recording."""

from __future__ import annotations

import asyncio

from agent_trace.collector import TraceCollector
from agent_trace.context import clear_current_trace, set_current_trace
from agent_trace.models import SpanKind, SpanRecord, TraceRecord


class TestAddSpan:
    def test_add_span_to_active_trace(self):
        trace = TraceRecord(query="test")
        token = set_current_trace(trace)
        try:
            span = SpanRecord(trace_id=trace.trace_id, name="test_span")
            TraceCollector.add_span(span)
            assert len(trace.spans) == 1
            assert trace.spans[0].name == "test_span"
        finally:
            clear_current_trace(token)

    def test_add_span_no_trace_is_noop(self):
        span = SpanRecord(trace_id="x", name="orphan")
        TraceCollector.add_span(span)  # Should not raise


class TestNodeSpan:
    async def test_records_span_with_timing(self):
        trace = TraceRecord(query="test")
        token = set_current_trace(trace)
        try:
            async with TraceCollector.node_span("planner", llm_provider="claude") as span:
                await asyncio.sleep(0.01)
                span.tokens_in = 100
                span.tokens_out = 50

            assert len(trace.spans) == 1
            recorded = trace.spans[0]
            assert recorded.name == "planner"
            assert recorded.kind == SpanKind.NODE
            assert recorded.llm_provider == "claude"
            assert recorded.latency_ms > 0
            assert recorded.tokens_in == 100
        finally:
            clear_current_trace(token)

    async def test_records_error_on_exception(self):
        trace = TraceRecord(query="test")
        token = set_current_trace(trace)
        try:
            try:
                async with TraceCollector.node_span("executor") as _span:
                    raise ValueError("boom")
            except ValueError:
                pass

            assert len(trace.spans) == 1
            assert trace.spans[0].success is False
            assert trace.spans[0].error == "boom"
        finally:
            clear_current_trace(token)

    async def test_no_trace_still_yields_span(self):
        """node_span works without active trace; just doesn't record."""
        async with TraceCollector.node_span("planner") as span:
            span.tokens_in = 50
        assert span.tokens_in == 50


class TestRecordToolCall:
    def test_records_tool_call_span(self):
        trace = TraceRecord(query="test")
        token = set_current_trace(trace)
        try:
            TraceCollector.record_tool_call(
                tool_name="web_search",
                args={"query": "test"},
                result_data={"data": "results"},
                latency_ms=150.0,
                success=True,
            )
            assert len(trace.spans) == 1
            span = trace.spans[0]
            assert span.name == "web_search"
            assert span.kind == SpanKind.TOOL_CALL
            assert span.latency_ms == 150.0
            assert span.success is True
        finally:
            clear_current_trace(token)

    def test_no_trace_is_noop(self):
        TraceCollector.record_tool_call(
            tool_name="web_search",
            args={},
            result_data={},
            latency_ms=0,
            success=True,
        )  # Should not raise
