"""Node wrappers for automatic tracing in the LangGraph graph."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from typing import Any

from agent_core.state import AgentState
from agent_trace.context import get_current_trace
from agent_trace.models import SpanKind, SpanRecord


def traced_node(
    node_name: str,
    fn: Callable[[AgentState], Awaitable[dict[str, Any]]],
) -> Callable[[AgentState], Awaitable[dict[str, Any]]]:
    """Wrap a graph node function to record a span in the current trace."""

    async def wrapper(state: AgentState) -> dict[str, Any]:
        trace = get_current_trace()
        if trace is None:
            return await fn(state)

        messages = state.get("messages", [])
        input_summary = str(messages[-1:])[:200] if messages else ""

        span = SpanRecord(
            trace_id=trace.trace_id,
            kind=SpanKind.NODE,
            name=node_name,
            node=node_name,
            llm_provider=state.get("llm_provider", ""),
            input_summary=input_summary,
        )
        start = time.monotonic()
        try:
            result = await fn(state)
            # Extract token/cost deltas from result
            if "total_tokens" in result:
                prev_tokens = state.get("total_tokens", 0)
                token_delta = max(0, result["total_tokens"] - prev_tokens)
                span.tokens_in = token_delta // 2
                span.tokens_out = token_delta - span.tokens_in
            if "total_cost" in result:
                prev_cost = state.get("total_cost", 0.0)
                span.cost_usd = max(0.0, result["total_cost"] - prev_cost)
            return result
        except Exception as exc:
            span.success = False
            span.error = str(exc)
            raise
        finally:
            span.latency_ms = (time.monotonic() - start) * 1000
            trace.spans.append(span)

    wrapper.__name__ = fn.__name__
    wrapper.__qualname__ = fn.__qualname__
    return wrapper
