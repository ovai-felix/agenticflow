"""Planner node: decides next action (tool_call, synthesize, or clarify)."""

from __future__ import annotations

import json
from typing import Any

from agent_core.errors import LLMContextOverflowError
from agent_core.llm.base import LLMBackend
from agent_core.prompts import PLANNER_SYSTEM_PROMPT
from agent_core.safety import detect_cycle, should_force_synthesis
from agent_core.state import AgentState, Message


def _build_planner_context(state: AgentState) -> str:
    """Format state context for the planner prompt."""
    # Summarize scratchpad (last 3 entries)
    scratchpad = state.get("scratchpad", [])
    if scratchpad:
        recent = scratchpad[-3:]
        summaries = []
        for entry in recent:
            success = entry.get("success", False)
            data_preview = str(entry.get("data", ""))[:200]
            error = entry.get("error", "")
            summaries.append(
                f"  - success={success}, data={data_preview}"
                + (f", error={error}" if error else "")
            )
        scratchpad_summary = "\n".join(summaries)
    else:
        scratchpad_summary = "No tool results yet."

    return PLANNER_SYSTEM_PROMPT.format(
        working_memory=state.get("working_memory", "") or "None yet.",
        structured_data=json.dumps(state.get("structured_data", {}), indent=2),
        step_count=state.get("step_count", 0),
        max_steps=state.get("max_steps", 5),
        scratchpad_summary=scratchpad_summary,
    )


def _parse_planner_output(
    content: str, tool_calls: list[dict[str, Any]]
) -> dict[str, Any]:
    """Parse the planner's response into a decision dict."""
    # If the LLM used native tool calling, extract the first tool call
    if tool_calls:
        tc = tool_calls[0]
        return {
            "action": "tool_call",
            "tool": tc["name"],
            "args": tc["args"],
            "tool_call_id": tc["id"],
        }

    # Otherwise, parse JSON from the content
    text = content.strip()
    # Strip markdown code fences if present
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(
            line for line in lines if not line.strip().startswith("```")
        )

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find JSON in the text
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end])
            except json.JSONDecodeError:
                pass
        # Return parse error sentinel for re-prompt
        return {"action": "_parse_error", "raw": content[:200]}


async def _call_llm_with_overflow_guard(
    llm: LLMBackend,
    messages: list[Message],
    tools: list[dict[str, Any]] | None = None,
) -> Any:
    """Call LLM with context overflow handling: truncate and retry once."""
    try:
        return await llm.chat(messages, tools=tools)
    except LLMContextOverflowError:
        # Truncate to last 3 messages and retry
        truncated = messages[-3:]
        return await llm.chat(truncated, tools=tools)


async def planner_node(
    state: AgentState,
    llm: LLMBackend,
    tool_schemas: list[dict[str, Any]],
) -> dict[str, Any]:
    """Analyze state and decide: tool_call, synthesize, or clarify."""
    step_count = state.get("step_count", 0)
    max_steps = state.get("max_steps", 5)
    total_tokens = state.get("total_tokens", 0)

    # Safety: force synthesis if budget exceeded
    if should_force_synthesis(step_count, max_steps, total_tokens):
        return {
            "status": "synthesizing",
            "current_plan": json.dumps(
                {"action": "synthesize", "reason": "budget_exceeded"}
            ),
        }

    # Build messages for the LLM
    context = _build_planner_context(state)
    llm_messages: list[Message] = [
        *state.get("messages", []),
        Message(role="user", content=context),
    ]

    try:
        response = await _call_llm_with_overflow_guard(llm, llm_messages, tool_schemas)
    except LLMContextOverflowError:
        return {
            "status": "synthesizing",
            "current_plan": json.dumps(
                {"action": "synthesize", "reason": "context_overflow"}
            ),
            "working_memory": (state.get("working_memory") or "")
            + "\n[Context truncated due to overflow]",
        }

    # Update token tracking
    new_tokens = total_tokens + response.input_tokens + response.output_tokens
    new_cost = state.get("total_cost", 0.0) + llm.get_cost(
        response.input_tokens, response.output_tokens
    )

    # Parse the decision
    decision = _parse_planner_output(response.content, response.tool_calls)

    # Re-prompt on parse error
    if decision.get("action") == "_parse_error":
        raw = decision.get("raw", "")
        reprompt_msg = (
            f"Your last response was invalid and could not be parsed: {raw}. "
            "Please respond with valid JSON."
        )
        llm_messages.append(Message(role="user", content=reprompt_msg))

        try:
            response2 = await _call_llm_with_overflow_guard(
                llm, llm_messages, tool_schemas
            )
        except LLMContextOverflowError:
            decision = {"action": "synthesize", "reason": "context_overflow"}
        else:
            new_tokens += response2.input_tokens + response2.output_tokens
            new_cost += llm.get_cost(response2.input_tokens, response2.output_tokens)
            decision = _parse_planner_output(response2.content, response2.tool_calls)

            # If still a parse error, fall back to synthesize
            if decision.get("action") == "_parse_error":
                decision = {"action": "synthesize", "reason": "parse_failure"}

    plan_str = json.dumps(decision, sort_keys=True)

    # Cycle detection
    previous_plan = state.get("_previous_plan")
    if detect_cycle(plan_str, previous_plan):
        return {
            "status": "synthesizing",
            "current_plan": json.dumps(
                {"action": "synthesize", "reason": "cycle_detected"}
            ),
            "total_tokens": new_tokens,
            "total_cost": new_cost,
        }

    action = decision.get("action", "synthesize")

    base_update: dict[str, Any] = {
        "current_plan": plan_str,
        "_previous_plan": plan_str,
        "total_tokens": new_tokens,
        "total_cost": new_cost,
    }

    if action == "tool_call":
        base_update["status"] = "executing"
    elif action == "clarify":
        base_update["status"] = "clarifying"
    else:
        base_update["status"] = "synthesizing"

    return base_update
