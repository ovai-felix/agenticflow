"""Tests for agent_trace.cost — CostTracker alerts, breakdown, dashboard."""

from __future__ import annotations

from agent_trace.cost import CostTracker
from agent_trace.models import SpanKind, SpanRecord, TraceRecord
from agent_trace.store import TraceStore


class TestCheckAlerts:
    def test_alert_when_cost_exceeds_threshold(self):
        tracker = CostTracker(threshold_usd=0.50)
        trace = TraceRecord(query="expensive")
        trace.spans = [
            SpanRecord(trace_id=trace.trace_id, cost_usd=0.60),
        ]
        trace.finalize()

        warnings = tracker.check_alerts(trace)
        assert len(warnings) == 1
        assert "COST ALERT" in warnings[0]
        assert "$0.6000" in warnings[0]

    def test_no_alert_below_threshold(self):
        tracker = CostTracker(threshold_usd=0.50)
        trace = TraceRecord(query="cheap")
        trace.spans = [
            SpanRecord(trace_id=trace.trace_id, cost_usd=0.01),
        ]
        trace.finalize()

        warnings = tracker.check_alerts(trace)
        assert warnings == []

    def test_custom_threshold(self):
        tracker = CostTracker(threshold_usd=0.01)
        trace = TraceRecord(query="test")
        trace.spans = [
            SpanRecord(trace_id=trace.trace_id, cost_usd=0.02),
        ]
        trace.finalize()

        warnings = tracker.check_alerts(trace)
        assert len(warnings) == 1


class TestBreakdown:
    def test_breakdown_by_provider_and_node(self):
        tracker = CostTracker()
        trace = TraceRecord(query="test")
        trace.spans = [
            SpanRecord(
                trace_id=trace.trace_id,
                name="planner",
                llm_provider="claude",
                cost_usd=0.005,
                tokens_in=100,
                tokens_out=50,
            ),
            SpanRecord(
                trace_id=trace.trace_id,
                name="synthesizer",
                llm_provider="claude",
                cost_usd=0.003,
                tokens_in=80,
                tokens_out=40,
            ),
            SpanRecord(
                trace_id=trace.trace_id,
                kind=SpanKind.TOOL_CALL,
                name="web_search",
                cost_usd=0.0,
            ),
        ]
        trace.finalize()

        result = tracker.breakdown(trace)
        assert result["total_cost_usd"] == 0.008
        assert result["by_provider"]["claude"] == 0.008
        assert result["by_node"]["planner"] == 0.005
        assert result["by_node"]["synthesizer"] == 0.003
        assert "web_search" not in result["by_node"]  # zero cost excluded
        assert result["total_tokens_in"] == 180
        assert result["total_tokens_out"] == 90


class TestRunningDashboard:
    async def test_aggregates_across_traces(self, tmp_path):
        store = TraceStore(json_dir=tmp_path)

        t1 = TraceRecord(query="q1", llm_provider="claude")
        t1.spans = [SpanRecord(trace_id=t1.trace_id, cost_usd=0.01)]
        t1.finalize()

        t2 = TraceRecord(query="q2", llm_provider="gpt4o")
        t2.spans = [SpanRecord(trace_id=t2.trace_id, cost_usd=0.02)]
        t2.finalize()

        await store.save(t1)
        await store.save(t2)

        dashboard = await CostTracker.running_dashboard(store)
        assert dashboard["total_cost_usd"] == 0.03
        assert dashboard["by_provider"]["claude"] == 0.01
        assert dashboard["by_provider"]["gpt4o"] == 0.02
        assert dashboard["trace_count"] == 2

    async def test_empty_store(self, tmp_path):
        store = TraceStore(json_dir=tmp_path / "empty")
        dashboard = await CostTracker.running_dashboard(store)
        assert dashboard["total_cost_usd"] == 0.0
        assert dashboard["trace_count"] == 0
