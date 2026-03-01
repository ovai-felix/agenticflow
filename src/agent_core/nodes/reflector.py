"""Reflector node: reviews tool output, updates working_memory and structured_data."""

from __future__ import annotations

import json
from typing import Any

from agent_core.errors import LLMContextOverflowError
from agent_core.llm.base import LLMBackend
from agent_core.prompts import REFLECTOR_SYSTEM_PROMPT
from agent_core.safety import should_force_synthesis
from agent_core.state import AgentState, Message


async def reflector_node(
    state: AgentState,
    llm: LLMBackend,
) -> dict[str, Any]:
    """Review latest tool output and decide next step."""
    step_count = state.get("step_count", 0)
    max_steps = state.get("max_steps", 5)
    total_tokens = state.get("total_tokens", 0)

    # If at budget, skip LLM call and force synthesis
    if should_force_synthesis(step_count, max_steps, total_tokens):
        return {"status": "synthesizing"}

    # Get the latest tool result
    scratchpad = state.get("scratchpad", [])
    latest_result = scratchpad[-1] if scratchpad else {}

    context = REFLECTOR_SYSTEM_PROMPT.format(
        tool_result=json.dumps(latest_result, indent=2, default=str)[:2000],
        working_memory=state.get("working_memory", "") or "None yet.",
        structured_data=json.dumps(state.get("structured_data", {}), indent=2),
        step_count=step_count,
        max_steps=max_steps,
    )

    llm_messages: list[Message] = [
        Message(role="user", content=context),
    ]

    try:
        response = await llm.chat(llm_messages)
    except LLMContextOverflowError:
        # Truncate and retry once
        try:
            response = await llm.chat(llm_messages[-3:])
        except LLMContextOverflowError:
            return {
                "status": "synthesizing",
                "working_memory": (state.get("working_memory") or "")
                + "\n[Reflection skipped due to context overflow]",
            }

    # Update token tracking
    new_tokens = total_tokens + response.input_tokens + response.output_tokens
    new_cost = state.get("total_cost", 0.0) + llm.get_cost(
        response.input_tokens, response.output_tokens
    )

    # Parse reflection
    reflection = _parse_reflection(response.content)

    update: dict[str, Any] = {
        "total_tokens": new_tokens,
        "total_cost": new_cost,
    }

    if reflection.get("working_memory"):
        update["working_memory"] = reflection["working_memory"]

    if reflection.get("structured_data"):
        update["structured_data"] = reflection["structured_data"]

    needs_more = reflection.get("needs_more_steps", False)
    if needs_more and not should_force_synthesis(step_count, max_steps, new_tokens):
        update["status"] = "planning"
    else:
        update["status"] = "synthesizing"

    return update


def _parse_reflection(content: str) -> dict[str, Any]:
    """Parse the reflector's JSON response."""
    text = content.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(
            line for line in lines if not line.strip().startswith("```")
        )

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end])
            except json.JSONDecodeError:
                pass
        # Fallback: use the raw text as working memory
        return {
            "working_memory": text[:500],
            "structured_data": {},
            "needs_more_steps": False,
        }
