"""Tests for evaluation metrics calculations."""

from __future__ import annotations

from agent_eval.metrics import MetricsCalculator
from agent_eval.models import (
    BenchmarkQuery,
    FailureCategory,
    QueryCategory,
    SingleRunResult,
)


def _query(**kwargs):
    defaults = {"query": "test", "category": QueryCategory.SIMPLE, "min_steps": 2}
    defaults.update(kwargs)
    return BenchmarkQuery(**defaults)


def _result(**kwargs):
    defaults = {"provider": "claude", "steps": 2, "final_answer": "answer"}
    defaults.update(kwargs)
    return SingleRunResult(**defaults)


class TestToolEfficiency:
    def test_perfect_efficiency(self):
        q = _query(min_steps=2)
        r = _result(steps=2)
        assert MetricsCalculator.tool_efficiency(r, q) == 1.0

    def test_over_steps(self):
        q = _query(min_steps=2)
        r = _result(steps=4)
        assert MetricsCalculator.tool_efficiency(r, q) == 0.5

    def test_fewer_steps_caps_at_one(self):
        q = _query(min_steps=3)
        r = _result(steps=2)
        assert MetricsCalculator.tool_efficiency(r, q) == 1.0

    def test_zero_steps(self):
        q = _query(min_steps=2)
        r = _result(steps=0)
        assert MetricsCalculator.tool_efficiency(r, q) == 0.0


class TestToolSelectionAccuracy:
    def test_all_expected_called(self):
        q = _query(expected_tools=["web_search", "code_interpreter"])
        r = _result(tool_calls=["web_search", "code_interpreter", "file_reader"])
        assert MetricsCalculator.tool_selection_accuracy(r, q) == 1.0

    def test_partial_match(self):
        q = _query(expected_tools=["web_search", "code_interpreter"])
        r = _result(tool_calls=["web_search"])
        assert MetricsCalculator.tool_selection_accuracy(r, q) == 0.5

    def test_no_match(self):
        q = _query(expected_tools=["web_search"])
        r = _result(tool_calls=["file_reader"])
        assert MetricsCalculator.tool_selection_accuracy(r, q) == 0.0

    def test_no_expected_tools(self):
        q = _query(expected_tools=[])
        r = _result(tool_calls=["web_search"])
        assert MetricsCalculator.tool_selection_accuracy(r, q) == 0.0


class TestAggregateProvider:
    def test_single_provider_aggregation(self):
        queries = [
            _query(query_id="q1", expected_tools=["web_search"]),
            _query(query_id="q2", expected_tools=["code_interpreter"]),
        ]
        results = [
            _result(
                query_id="q1",
                provider="claude",
                steps=2,
                cost_usd=0.01,
                latency_ms=100,
                tool_calls=["web_search"],
                task_completion_score=0.8,
                output_quality_score=4.0,
                failure_categories=[FailureCategory.NO_FAILURE],
            ),
            _result(
                query_id="q2",
                provider="claude",
                steps=3,
                cost_usd=0.02,
                latency_ms=200,
                tool_calls=["code_interpreter"],
                task_completion_score=0.6,
                output_quality_score=3.0,
                failure_categories=[FailureCategory.NO_FAILURE],
            ),
        ]
        agg = MetricsCalculator.aggregate_provider(results, queries, "claude")
        assert agg.provider == "claude"
        assert agg.total_runs == 2
        assert agg.completion_rate == 1.0
        assert agg.avg_task_completion == 0.7
        assert agg.avg_output_quality == 3.5
        assert agg.avg_cost_usd == 0.015
        assert agg.total_cost_usd == 0.03

    def test_empty_results(self):
        agg = MetricsCalculator.aggregate_provider([], [], "claude")
        assert agg.total_runs == 0
        assert agg.completion_rate == 0.0

    def test_filters_by_provider(self):
        queries = [_query(query_id="q1")]
        results = [
            _result(query_id="q1", provider="claude"),
            _result(query_id="q1", provider="gpt4o"),
        ]
        agg = MetricsCalculator.aggregate_provider(results, queries, "claude")
        assert agg.total_runs == 1

    def test_failure_breakdown(self):
        queries = [_query(query_id="q1")]
        results = [
            _result(
                query_id="q1",
                provider="claude",
                failure_categories=[FailureCategory.WRONG_TOOL, FailureCategory.TIMEOUT],
            ),
        ]
        agg = MetricsCalculator.aggregate_provider(results, queries, "claude")
        assert agg.failure_breakdown[FailureCategory.WRONG_TOOL] == 1
        assert agg.failure_breakdown[FailureCategory.TIMEOUT] == 1

    def test_timeout_not_counted_as_completed(self):
        queries = [_query(query_id="q1"), _query(query_id="q2")]
        results = [
            _result(query_id="q1", provider="claude", final_answer="good"),
            _result(query_id="q2", provider="claude", final_answer="Query timed out"),
        ]
        agg = MetricsCalculator.aggregate_provider(results, queries, "claude")
        assert agg.completion_rate == 0.5
