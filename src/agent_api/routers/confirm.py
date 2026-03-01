"""POST /agent/confirm — approve or reject pending tool confirmation."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from agent_api.dependencies import get_confirmation_handler
from agent_api.schemas import ConfirmRequest, ConfirmResponse

router = APIRouter(prefix="/agent", tags=["agent"])


@router.post("/confirm", response_model=ConfirmResponse)
async def confirm_tool(
    body: ConfirmRequest,
    handler=Depends(get_confirmation_handler),
):
    """Approve or reject a pending tool confirmation."""
    resolved = handler.resolve(body.session_id, body.approved)
    if not resolved:
        raise HTTPException(
            status_code=404,
            detail=f"No pending confirmation for session {body.session_id}",
        )
    action = "approved" if body.approved else "rejected"
    return ConfirmResponse(status="ok", message=f"Tool execution {action}")
