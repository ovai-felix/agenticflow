"""POST /agent/chat — SSE streaming endpoint."""

from __future__ import annotations

import asyncio
import json
import traceback

from fastapi import APIRouter, Depends

from agent_api.dependencies import get_session_manager
from agent_api.schemas import ChatRequest

router = APIRouter(prefix="/agent", tags=["agent"])


@router.post("/chat")
async def chat_agent(
    body: ChatRequest,
    manager=Depends(get_session_manager),
):
    """Execute a query with SSE streaming for real-time status updates."""
    from sse_starlette.sse import EventSourceResponse

    queue: asyncio.Queue[dict] = asyncio.Queue()

    async def _run():
        session_id = body.session_id
        try:
            if not session_id:
                session_id = await manager.create_session(
                    llm_provider=body.llm_provider
                )
                await queue.put(
                    {"event": "status", "data": json.dumps({"session_id": session_id})}
                )

            await queue.put(
                {"event": "status", "data": json.dumps({"status": "running"})}
            )

            result = await manager.run_turn(
                session_id=session_id,
                query=body.query,
                max_steps=body.max_steps,
            )

            await queue.put(
                {
                    "event": "done",
                    "data": json.dumps(
                        {
                            "session_id": session_id,
                            "final_answer": result.get("final_answer", "") or "",
                            "status": result.get("status", "done"),
                            "trace_id": result.get("trace_id", ""),
                        }
                    ),
                }
            )
        except Exception as exc:
            await queue.put(
                {
                    "event": "error",
                    "data": json.dumps(
                        {"error": str(exc), "detail": traceback.format_exc()[:500]}
                    ),
                }
            )
        finally:
            await queue.put(None)  # sentinel

    async def _event_generator():
        task = asyncio.create_task(_run())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item
        finally:
            if not task.done():
                task.cancel()

    return EventSourceResponse(_event_generator())
