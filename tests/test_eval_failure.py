"""Tests for failure analysis."""

from __future__ import annotations

from agent_eval.failure import FailureAnalyzer
from agent_eval.models import (
    BenchmarkQuery,
    FailureCategory,
    QueryCategory,
    SingleRunResult,
)
from agent_trace.models import SpanKind, SpanRecord, TraceRecord


def _make_query(**kwargs):
    defaults = {"query": "test", "category": QueryCategory.SIMPLE, "min_steps": 1}
    defaults.update(kwargs)
    return BenchmarkQuery(**defaults)


def _make_result(**kwargs):
    defaults = {"final_answer": "some answer", "tool_calls": ["web_search"]}
    defaults.update(kwargs)
    return SingleRunResult(**defaults)


def _make_trace(spans=None):
    trace = TraceRecord(query="test")
    if spans:
        trace.spans = spans
    return trace


class TestFailureAnalyzer:
    def test_no_failure_when_all_good(self):
        query = _make_query(expected_tools=["web_search"])
        result = _make_result(tool_calls=["web_search"])
        trace = _make_trace(
            [SpanRecord(kind=SpanKind.TOOL_CALL, name="web_search", success=True)]
        )
        failures = FailureAnalyzer.analyze(result, query, trace)
        assert failures == [FailureCategory.NO_FAILURE]

    def test_timeout_detected(self):
        query = _make_query()
        result = _make_result(final_answer="Query timed out")
        failures = FailureAnalyzer.analyze(result, query)
        assert FailureCategory.TIMEOUT in failures

    def test_cycle_detected(self):
        query = _make_query(expected_tools=["web_search"])
        result = _make_result(tool_calls=["web_search"])
        trace = _make_trace(
            [
                SpanRecord(
                    kind=SpanKind.TOOL_CALL,
                    name="web_search",
                    success=True,
                    metadata={"cycle_detected": True},
                )
            ]
        )
        failures = FailureAnalyzer.analyze(result, query, trace)
        assert FailureCategory.CYCLE in failures

    def test_malformed_call_detected(self):
        query = _make_query(expected_tools=[])
        result = _make_result(tool_calls=[])
        trace = _make_trace(
            [SpanRecord(kind=SpanKind.NODE, name="executor", metadata={"malformed_call": True})]
        )
        failures = FailureAnalyzer.analyze(result, query, trace)
        assert FailureCategory.MALFORMED_CALL in failures

    def test_parse_error_detected_as_malformed(self):
        query = _make_query(expected_tools=[])
        result = _make_result(tool_calls=[])
        trace = _make_trace(
            [SpanRecord(kind=SpanKind.NODE, name="executor", metadata={"parse_error": True})]
        )
        failures = FailureAnalyzer.analyze(result, query, trace)
        assert FailureCategory.MALFORMED_CALL in failures

    def test_wrong_tool_detected(self):
        query = _make_query(expected_tools=["web_search", "code_interpreter"])
        result = _make_result(tool_calls=["web_search"])
        trace = _make_trace(
            [SpanRecord(kind=SpanKind.TOOL_CALL, name="web_search", success=True)]
        )
        failures = FailureAnalyzer.analyze(result, query, trace)
        assert FailureCategory.WRONG_TOOL in failures

    def test_wrong_args_detected(self):
        query = _make_query(expected_tools=["web_search"])
        result = _make_result(tool_calls=["web_search"])
        trace = _make_trace(
            [SpanRecord(kind=SpanKind.TOOL_CALL, name="web_search", success=False)]
        )
        failures = FailureAnalyzer.analyze(result, query, trace)
        assert FailureCategory.WRONG_ARGS in failures

    def test_missed_clarification_detected(self):
        query = _make_query(
            category=QueryCategory.CLARIFICATION, expected_tools=[]
        )
        result = _make_result(final_answer="Here is my response", tool_calls=[])
        trace = _make_trace([SpanRecord(kind=SpanKind.NODE, name="planner")])
        failures = FailureAnalyzer.analyze(result, query, trace)
        assert FailureCategory.MISSED_CLARIFICATION in failures

    def test_clarification_not_missed_when_clarify_span(self):
        query = _make_query(
            category=QueryCategory.CLARIFICATION, expected_tools=[]
        )
        result = _make_result(final_answer="", tool_calls=[])
        trace = _make_trace([SpanRecord(kind=SpanKind.NODE, name="clarify")])
        failures = FailureAnalyzer.analyze(result, query, trace)
        assert FailureCategory.MISSED_CLARIFICATION not in failures

    def test_hallucination_detected(self):
        query = _make_query(expected_tools=["web_search"])
        result = _make_result(final_answer="Made up answer", tool_calls=[])
        trace = _make_trace([SpanRecord(kind=SpanKind.NODE, name="synthesizer")])
        failures = FailureAnalyzer.analyze(result, query, trace)
        assert FailureCategory.HALLUCINATION in failures

    def test_no_trace_only_checks_timeout(self):
        query = _make_query()
        result = _make_result(final_answer="good answer")
        failures = FailureAnalyzer.analyze(result, query, trace=None)
        assert failures == [FailureCategory.NO_FAILURE]
