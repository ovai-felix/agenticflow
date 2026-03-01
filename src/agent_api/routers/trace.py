"""GET /agent/trace/{id} — retrieve trace with Mermaid diagram."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from agent_api.dependencies import get_trace_store
from agent_api.schemas import TraceResponse

router = APIRouter(prefix="/agent", tags=["agent"])


@router.get("/trace/{trace_id}", response_model=TraceResponse)
async def get_trace(
    trace_id: str,
    trace_store=Depends(get_trace_store),
):
    """Retrieve a trace record with a pre-rendered Mermaid diagram."""
    trace = await trace_store.load(trace_id)
    if trace is None:
        raise HTTPException(status_code=404, detail=f"Trace {trace_id} not found")

    from agent_trace.mermaid import MermaidRenderer

    mermaid = MermaidRenderer.render(trace)

    return TraceResponse(
        trace_id=trace.trace_id,
        query=trace.query,
        llm_provider=trace.llm_provider,
        status=trace.status,
        total_tokens_in=trace.total_tokens_in,
        total_tokens_out=trace.total_tokens_out,
        total_cost_usd=trace.total_cost_usd,
        total_latency_ms=trace.total_latency_ms,
        span_count=len(trace.spans),
        mermaid=mermaid,
    )
