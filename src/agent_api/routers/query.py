"""POST /agent/query — synchronous query endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from agent_api.dependencies import get_session_manager
from agent_api.schemas import QueryRequest, QueryResponse

router = APIRouter(prefix="/agent", tags=["agent"])


@router.post("/query", response_model=QueryResponse)
async def query_agent(
    body: QueryRequest,
    manager=Depends(get_session_manager),
):
    """Execute a single-turn query and return the result."""
    session_id = body.session_id
    if not session_id:
        session_id = await manager.create_session(llm_provider=body.llm_provider)

    result = await manager.run_turn(
        session_id=session_id,
        query=body.query,
        max_steps=body.max_steps,
    )

    return QueryResponse(
        session_id=session_id,
        final_answer=result.get("final_answer", "") or "",
        status=result.get("status", "done"),
        working_memory=result.get("working_memory", ""),
        structured_data=result.get("structured_data", {}),
        total_tokens=result.get("total_tokens", 0),
        cost_usd=result.get("cost_usd", 0.0),
        trace_id=result.get("trace_id", ""),
        warnings=result.get("warnings", []),
    )
