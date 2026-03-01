"""LLM comparison runner: run the same query across multiple backends."""

from __future__ import annotations

import asyncio
from typing import Any

from pydantic import BaseModel, Field

from agent_trace.context import clear_current_trace, set_current_trace
from agent_trace.models import TraceRecord


class ComparisonResult(BaseModel):
    """Metrics from running a query on a single LLM backend."""

    provider: str = ""
    trace: TraceRecord = Field(default_factory=TraceRecord)
    steps: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    final_answer: str = ""
    tool_calls: list[str] = Field(default_factory=list)


class ComparisonRunner:
    """Run the same query across multiple LLM backends and collect metrics."""

    def __init__(
        self,
        backends: dict[str, Any],
        registry: Any,
    ) -> None:
        self._backends = backends
        self._registry = registry

    async def run_comparison(
        self,
        query: str,
        max_steps: int = 5,
    ) -> list[ComparisonResult]:
        """Run query sequentially across all backends, return comparison."""
        from agent_core.graph import build_graph
        from agent_core.state import make_initial_state

        results: list[ComparisonResult] = []
        for provider_name, llm in self._backends.items():
            trace = TraceRecord(query=query, llm_provider=provider_name)
            token = set_current_trace(trace)
            try:
                graph = build_graph(llm, self._registry)
                state = make_initial_state(
                    query, llm_provider=provider_name, max_steps=max_steps
                )
                completed = await asyncio.wait_for(
                    graph.ainvoke(
                        state,
                        config={
                            "configurable": {
                                "thread_id": f"cmp-{trace.trace_id}"
                            }
                        },
                    ),
                    timeout=90.0,
                )
                trace.finalize()

                results.append(
                    ComparisonResult(
                        provider=provider_name,
                        trace=trace,
                        steps=completed.get("step_count", 0),
                        total_tokens=trace.total_tokens_in + trace.total_tokens_out,
                        cost_usd=trace.total_cost_usd,
                        latency_ms=trace.total_latency_ms,
                        final_answer=completed.get("final_answer", "") or "",
                        tool_calls=[
                            s.name for s in trace.spans if s.kind == "tool_call"
                        ],
                    )
                )
            except TimeoutError:
                trace.finalize()
                results.append(
                    ComparisonResult(
                        provider=provider_name,
                        trace=trace,
                        final_answer="Query timed out",
                    )
                )
            finally:
                clear_current_trace(token)
        return results
