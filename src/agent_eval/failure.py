"""Failure analysis: categorize failures from trace spans."""

from __future__ import annotations

from agent_eval.models import BenchmarkQuery, FailureCategory, SingleRunResult
from agent_trace.models import SpanKind, SpanRecord, TraceRecord


class FailureAnalyzer:
    """Static, pure, deterministic failure categorization from trace data."""

    @staticmethod
    def analyze(
        result: SingleRunResult,
        query: BenchmarkQuery,
        trace: TraceRecord | None = None,
    ) -> list[FailureCategory]:
        """Detect failure categories from a run result and its trace."""
        failures: list[FailureCategory] = []

        # Timeout detection: answer text indicates timeout
        if "timed out" in result.final_answer.lower():
            failures.append(FailureCategory.TIMEOUT)

        if trace is not None:
            # Cycle detection: span metadata indicates repeated planning
            if _has_cycle(trace.spans):
                failures.append(FailureCategory.CYCLE)

            # Malformed call: span metadata indicates parse/validation errors
            if _has_malformed_call(trace.spans):
                failures.append(FailureCategory.MALFORMED_CALL)

            # Wrong tool: set mismatch with expected tools
            if query.expected_tools and _has_wrong_tool(result.tool_calls, query.expected_tools):
                failures.append(FailureCategory.WRONG_TOOL)

            # Wrong args: failed tool spans
            if _has_wrong_args(trace.spans):
                failures.append(FailureCategory.WRONG_ARGS)

            # Missed clarification: query expects clarification but no clarify span
            if (
                query.category == "clarification"
                and not _has_clarify_span(trace.spans)
            ):
                failures.append(FailureCategory.MISSED_CLARIFICATION)

            # Hallucination: has a non-empty answer but no tool calls were made
            tool_spans = [s for s in trace.spans if s.kind == SpanKind.TOOL_CALL]
            if (
                result.final_answer
                and "timed out" not in result.final_answer.lower()
                and query.expected_tools
                and len(tool_spans) == 0
            ):
                failures.append(FailureCategory.HALLUCINATION)

        if not failures:
            failures.append(FailureCategory.NO_FAILURE)

        return failures


def _has_cycle(spans: list[SpanRecord]) -> bool:
    """Check if any span metadata indicates a cycle was detected."""
    for span in spans:
        if span.metadata.get("cycle_detected"):
            return True
    return False


def _has_malformed_call(spans: list[SpanRecord]) -> bool:
    """Check if any span metadata indicates a malformed tool call."""
    for span in spans:
        if span.metadata.get("malformed_call"):
            return True
        if span.metadata.get("parse_error"):
            return True
    return False


def _has_wrong_tool(actual_tools: list[str], expected_tools: list[str]) -> bool:
    """Check if expected tools are missing from actual tool calls."""
    actual_set = set(actual_tools)
    expected_set = set(expected_tools)
    return not expected_set.issubset(actual_set)


def _has_wrong_args(spans: list[SpanRecord]) -> bool:
    """Check if any tool call spans failed (indicating wrong arguments)."""
    for span in spans:
        if span.kind == SpanKind.TOOL_CALL and not span.success:
            return True
    return False


def _has_clarify_span(spans: list[SpanRecord]) -> bool:
    """Check if a clarification node was invoked."""
    for span in spans:
        if span.name == "clarify" or span.node == "clarify":
            return True
    return False
