"""Clarify node: pauses graph for user clarification."""

from __future__ import annotations

import json
from typing import Any

from agent_core.state import AgentState, Message


async def clarify_node(state: AgentState) -> dict[str, Any]:
    """Extract question from plan, add to messages, pause for user."""
    plan = json.loads(state.get("current_plan", "{}"))
    question = plan.get("question", "Could you please clarify your request?")

    return {
        "messages": [Message(role="assistant", content=question)],
        "step_count": state.get("step_count", 0) + 1,
        "status": "clarifying",
    }
