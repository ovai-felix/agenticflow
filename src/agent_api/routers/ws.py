"""WebSocket /ws/agent — real-time multi-turn conversation."""

from __future__ import annotations

import json
import traceback

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from agent_api.schemas import WSMessage

router = APIRouter(tags=["websocket"])


@router.websocket("/ws/agent")
async def websocket_agent(websocket: WebSocket):
    """WebSocket endpoint for real-time multi-turn agent conversations."""
    await websocket.accept()
    manager = websocket.app.state.session_manager
    confirmation_handler = websocket.app.state.confirmation_handler

    session_id: str | None = None

    try:
        while True:
            raw = await websocket.receive_text()
            msg = WSMessage.model_validate_json(raw)

            if msg.action == "query":
                if not session_id and not msg.session_id:
                    session_id = await manager.create_session(
                        llm_provider=msg.llm_provider
                    )
                    await websocket.send_text(
                        json.dumps({"event": "session_created", "session_id": session_id})
                    )
                elif msg.session_id:
                    session_id = msg.session_id

                try:
                    await websocket.send_text(
                        json.dumps({"event": "status", "status": "running"})
                    )
                    result = await manager.run_turn(
                        session_id=session_id,
                        query=msg.query,
                        max_steps=msg.max_steps,
                    )
                    await websocket.send_text(
                        json.dumps(
                            {
                                "event": "done",
                                "session_id": session_id,
                                "final_answer": result.get("final_answer", "") or "",
                                "status": result.get("status", "done"),
                                "trace_id": result.get("trace_id", ""),
                            }
                        )
                    )
                except Exception as exc:
                    await websocket.send_text(
                        json.dumps(
                            {
                                "event": "error",
                                "error": str(exc),
                                "detail": traceback.format_exc()[:500],
                            }
                        )
                    )

            elif msg.action == "confirm":
                if session_id and msg.approved is not None:
                    resolved = confirmation_handler.resolve(session_id, msg.approved)
                    await websocket.send_text(
                        json.dumps({"event": "confirm_ack", "resolved": resolved})
                    )

    except WebSocketDisconnect:
        pass
