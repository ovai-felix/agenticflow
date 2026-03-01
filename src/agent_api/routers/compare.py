"""POST /agent/compare — run query across all LLM backends."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from agent_api.dependencies import get_comparison_runner
from agent_api.schemas import CompareProviderResult, CompareRequest, CompareResponse

router = APIRouter(prefix="/agent", tags=["agent"])


@router.post("/compare", response_model=CompareResponse)
async def compare_llms(
    body: CompareRequest,
    runner=Depends(get_comparison_runner),
):
    """Run the same query across all configured LLM backends and compare."""
    results = await runner.run_comparison(body.query, max_steps=body.max_steps)

    provider_results = []
    for cr in results:
        provider_results.append(
            CompareProviderResult(
                provider=cr.provider,
                final_answer=cr.final_answer,
                steps=cr.steps,
                total_tokens=cr.total_tokens,
                cost_usd=cr.cost_usd,
                latency_ms=cr.latency_ms,
                tool_calls=cr.tool_calls,
                trace_id=cr.trace.trace_id,
            )
        )

    return CompareResponse(query=body.query, results=provider_results)
