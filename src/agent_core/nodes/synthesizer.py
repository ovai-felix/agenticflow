"""Synthesizer node: produces final markdown answer."""

from __future__ import annotations

import json
from typing import Any

from agent_core.errors import LLMContextOverflowError
from agent_core.llm.base import LLMBackend
from agent_core.prompts import SYNTHESIZER_SYSTEM_PROMPT
from agent_core.state import AgentState, Message


async def synthesizer_node(
    state: AgentState,
    llm: LLMBackend,
) -> dict[str, Any]:
    """Produce a final answer from gathered context."""
    working_memory = state.get("working_memory", "") or "No specific findings."

    # Add disclaimer if tools failed
    if state.get("tool_failure_count", 0) >= 1:
        working_memory += (
            "\n\nNote: Some tool calls failed during this query. "
            "Results may be incomplete."
        )

    context = SYNTHESIZER_SYSTEM_PROMPT.format(
        working_memory=working_memory,
        structured_data=json.dumps(state.get("structured_data", {}), indent=2),
    )

    # Include the full conversation for context
    llm_messages: list[Message] = [
        Message(role="system", content=context),
        *state.get("messages", []),
    ]

    try:
        response = await llm.chat(llm_messages)
    except LLMContextOverflowError:
        # Truncate to system + last 3 messages and retry
        truncated = [llm_messages[0], *llm_messages[-3:]]
        try:
            response = await llm.chat(truncated)
        except LLMContextOverflowError:
            # Last resort: return working memory as the answer
            return {
                "final_answer": working_memory
                + "\n\n[Unable to synthesize full answer due to context overflow]",
                "status": "done",
                "total_tokens": state.get("total_tokens", 0),
                "total_cost": state.get("total_cost", 0.0),
            }

    new_tokens = (
        state.get("total_tokens", 0)
        + response.input_tokens
        + response.output_tokens
    )
    new_cost = state.get("total_cost", 0.0) + llm.get_cost(
        response.input_tokens, response.output_tokens
    )

    return {
        "final_answer": response.content,
        "status": "done",
        "total_tokens": new_tokens,
        "total_cost": new_cost,
    }
