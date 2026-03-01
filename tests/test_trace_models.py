"""Tests for agent_trace.models — SpanRecord, TraceRecord, serialization."""

from __future__ import annotations

from agent_trace.models import SpanKind, SpanRecord, TraceRecord


class TestSpanRecord:
    def test_defaults(self):
        span = SpanRecord(trace_id="t1", name="planner")
        assert span.trace_id == "t1"
        assert span.name == "planner"
        assert span.kind == SpanKind.NODE
        assert span.success is True
        assert span.tokens_in == 0
        assert len(span.span_id) == 12

    def test_tool_call_span(self):
        span = SpanRecord(
            trace_id="t1",
            kind=SpanKind.TOOL_CALL,
            name="web_search",
            latency_ms=150.0,
            success=False,
            error="timeout",
        )
        assert span.kind == SpanKind.TOOL_CALL
        assert span.error == "timeout"


class TestTraceRecord:
    def test_defaults(self):
        trace = TraceRecord(query="test query")
        assert trace.status == "running"
        assert trace.spans == []
        assert len(trace.trace_id) == 32

    def test_finalize(self):
        trace = TraceRecord(query="test")
        trace.spans = [
            SpanRecord(
                trace_id=trace.trace_id, tokens_in=100, tokens_out=50,
                cost_usd=0.01, latency_ms=500,
            ),
            SpanRecord(
                trace_id=trace.trace_id, tokens_in=200, tokens_out=75,
                cost_usd=0.02, latency_ms=300,
            ),
        ]
        trace.finalize()

        assert trace.total_tokens_in == 300
        assert trace.total_tokens_out == 125
        assert trace.total_cost_usd == 0.03
        assert trace.total_latency_ms == 800
        assert trace.status == "completed"
        assert trace.completed_at is not None

    def test_redis_round_trip(self):
        trace = TraceRecord(query="round trip test", session_id="s1")
        trace.spans.append(
            SpanRecord(trace_id=trace.trace_id, name="planner", latency_ms=100)
        )
        trace.finalize()

        data = trace.to_redis_bytes()
        restored = TraceRecord.from_redis_bytes(data)

        assert restored.trace_id == trace.trace_id
        assert restored.query == "round trip test"
        assert restored.session_id == "s1"
        assert len(restored.spans) == 1
        assert restored.spans[0].name == "planner"
        assert restored.status == "completed"


class TestSpanKind:
    def test_values(self):
        assert SpanKind.NODE == "node"
        assert SpanKind.TOOL_CALL == "tool_call"
        assert SpanKind.LLM_CALL == "llm_call"
