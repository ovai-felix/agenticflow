"""Cost tracking: per-query breakdown, alerts, and running dashboard."""

from __future__ import annotations

from typing import Any

from agent_trace.models import TraceRecord

DEFAULT_COST_THRESHOLD = 0.50


class CostTracker:
    """Per-query cost breakdown and alerts."""

    def __init__(self, threshold_usd: float = DEFAULT_COST_THRESHOLD) -> None:
        self._threshold = threshold_usd

    def check_alerts(self, trace: TraceRecord) -> list[str]:
        """Return warning strings if cost exceeds threshold."""
        warnings: list[str] = []
        if trace.total_cost_usd > self._threshold:
            warnings.append(
                f"COST ALERT: Query cost ${trace.total_cost_usd:.4f} "
                f"exceeds threshold ${self._threshold:.2f}"
            )
        return warnings

    def breakdown(self, trace: TraceRecord) -> dict[str, Any]:
        """Per-provider and per-node cost breakdown from a single trace."""
        by_provider: dict[str, float] = {}
        by_node: dict[str, float] = {}
        for span in trace.spans:
            if span.cost_usd > 0:
                by_provider[span.llm_provider] = (
                    by_provider.get(span.llm_provider, 0) + span.cost_usd
                )
                by_node[span.name] = by_node.get(span.name, 0) + span.cost_usd
        return {
            "total_cost_usd": trace.total_cost_usd,
            "by_provider": by_provider,
            "by_node": by_node,
            "total_tokens_in": trace.total_tokens_in,
            "total_tokens_out": trace.total_tokens_out,
        }

    @staticmethod
    async def running_dashboard(
        store: Any, limit: int = 50
    ) -> dict[str, Any]:
        """Aggregate costs across recent traces."""
        trace_ids = await store.list_traces(limit=limit)
        by_provider: dict[str, float] = {}
        total = 0.0
        for tid in trace_ids:
            trace = await store.load(tid)
            if trace is None:
                continue
            total += trace.total_cost_usd
            prov = trace.llm_provider or "unknown"
            by_provider[prov] = by_provider.get(prov, 0) + trace.total_cost_usd
        return {
            "total_cost_usd": total,
            "by_provider": by_provider,
            "trace_count": len(trace_ids),
        }
