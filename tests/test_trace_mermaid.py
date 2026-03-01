"""Tests for agent_trace.mermaid — Mermaid diagram generation."""

from __future__ import annotations

from agent_trace.mermaid import MermaidRenderer
from agent_trace.models import SpanKind, SpanRecord, TraceRecord


def _sample_trace() -> TraceRecord:
    trace = TraceRecord(query="What is the weather?", llm_provider="claude")
    trace.spans = [
        SpanRecord(
            trace_id=trace.trace_id,
            kind=SpanKind.NODE,
            name="planner",
            latency_ms=500,
            tokens_in=100,
            tokens_out=50,
            cost_usd=0.005,
        ),
        SpanRecord(
            trace_id=trace.trace_id,
            kind=SpanKind.TOOL_CALL,
            name="web_search",
            latency_ms=200,
        ),
        SpanRecord(
            trace_id=trace.trace_id,
            kind=SpanKind.NODE,
            name="reflector",
            latency_ms=300,
            tokens_in=80,
            tokens_out=40,
            cost_usd=0.003,
        ),
        SpanRecord(
            trace_id=trace.trace_id,
            kind=SpanKind.NODE,
            name="synthesizer",
            latency_ms=400,
            tokens_in=90,
            tokens_out=60,
            cost_usd=0.004,
        ),
    ]
    trace.finalize()
    return trace


class TestMermaidRenderer:
    def test_starts_with_graph_td(self):
        trace = _sample_trace()
        output = MermaidRenderer.render(trace)
        assert output.startswith("graph TD")

    def test_contains_start_and_finish(self):
        trace = _sample_trace()
        output = MermaidRenderer.render(trace)
        assert "START" in output
        assert "FINISH" in output

    def test_contains_span_nodes(self):
        trace = _sample_trace()
        output = MermaidRenderer.render(trace)
        assert "S0" in output
        assert "S1" in output
        assert "S2" in output
        assert "S3" in output

    def test_contains_node_names(self):
        trace = _sample_trace()
        output = MermaidRenderer.render(trace)
        assert "planner" in output
        assert "web_search" in output
        assert "reflector" in output
        assert "synthesizer" in output

    def test_contains_edges(self):
        trace = _sample_trace()
        output = MermaidRenderer.render(trace)
        assert "START --> S0" in output
        assert "S0 --> S1" in output
        assert "S3 --> FINISH" in output

    def test_contains_style_definitions(self):
        trace = _sample_trace()
        output = MermaidRenderer.render(trace)
        assert "classDef cls_blue" in output
        assert "classDef cls_green" in output
        assert "classDef cls_yellow" in output
        assert "classDef cls_red" in output
        assert "classDef cls_purple" in output

    def test_applies_correct_colors(self):
        trace = _sample_trace()
        output = MermaidRenderer.render(trace)
        assert "class S0 cls_blue" in output  # planner
        assert "class S1 cls_green" in output  # tool_call
        assert "class S2 cls_yellow" in output  # reflector
        assert "class S3 cls_purple" in output  # synthesizer

    def test_error_span_gets_red(self):
        trace = TraceRecord(query="test")
        trace.spans = [
            SpanRecord(
                trace_id=trace.trace_id,
                name="executor",
                success=False,
                error="timeout",
                latency_ms=100,
            ),
        ]
        trace.finalize()
        output = MermaidRenderer.render(trace)
        assert "class S0 cls_red" in output
        assert "ERR:" in output

    def test_cost_and_latency_in_labels(self):
        trace = _sample_trace()
        output = MermaidRenderer.render(trace)
        assert "$0.005" in output or "$0.0050" in output
        assert "500ms" in output

    def test_empty_trace(self):
        trace = TraceRecord(query="empty")
        trace.finalize()
        output = MermaidRenderer.render(trace)
        assert "graph TD" in output
        assert "START --> FINISH" in output

    def test_query_in_start_node(self):
        trace = TraceRecord(query="What is the weather?")
        trace.finalize()
        output = MermaidRenderer.render(trace)
        assert "What is the weather?" in output
