"""TraceCollector: records spans into the current trace."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from agent_trace.context import get_current_trace
from agent_trace.models import SpanKind, SpanRecord


class TraceCollector:
    """Static methods to record spans into the active trace."""

    @staticmethod
    def add_span(span: SpanRecord) -> None:
        """Append a span to the current trace. No-op if no trace is active."""
        trace = get_current_trace()
        if trace is not None:
            trace.spans.append(span)

    @staticmethod
    @asynccontextmanager
    async def node_span(
        node_name: str,
        llm_provider: str = "",
        input_summary: str = "",
    ) -> AsyncIterator[SpanRecord]:
        """Context manager that times a node and records the span."""
        trace = get_current_trace()
        trace_id = trace.trace_id if trace else ""
        span = SpanRecord(
            trace_id=trace_id,
            kind=SpanKind.NODE,
            name=node_name,
            node=node_name,
            llm_provider=llm_provider,
            input_summary=input_summary[:200],
        )
        start = time.monotonic()
        try:
            yield span
        except Exception as exc:
            span.success = False
            span.error = str(exc)
            raise
        finally:
            span.latency_ms = (time.monotonic() - start) * 1000
            if trace is not None:
                trace.spans.append(span)

    @staticmethod
    def record_tool_call(
        tool_name: str,
        args: dict[str, Any],
        result_data: dict[str, Any],
        latency_ms: float,
        success: bool,
        error: str | None = None,
    ) -> None:
        """Record a tool call span. No-op if no trace is active."""
        trace = get_current_trace()
        if trace is None:
            return
        span = SpanRecord(
            trace_id=trace.trace_id,
            kind=SpanKind.TOOL_CALL,
            name=tool_name,
            input_summary=str(args)[:200],
            output=str(result_data.get("data", ""))[:200],
            latency_ms=latency_ms,
            success=success,
            error=error,
        )
        trace.spans.append(span)
