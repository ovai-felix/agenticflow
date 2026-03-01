"""Executor node: calls tools via ToolRegistry with retry and failure tracking."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from agent_core.safety import check_tool_dedup, store_tool_result
from agent_core.state import AgentState, Message, tool_result_to_dict
from agent_tools import ToolRegistry

_CONFIRMATION_TIMEOUT_SECONDS = 300  # 5 minutes


async def executor_node(
    state: AgentState,
    registry: ToolRegistry,
) -> dict[str, Any]:
    """Execute the tool call from the current plan."""
    plan = json.loads(state.get("current_plan", "{}"))
    tool_name = plan.get("tool", "")
    tool_args = plan.get("args", {})
    current_failure_count = state.get("tool_failure_count", 0)

    if not tool_name:
        return {
            "status": "reflecting",
            "scratchpad": [{"success": False, "error": "No tool specified in plan"}],
            "step_count": state.get("step_count", 0) + 1,
        }

    # Deduplication check
    cache = state.get("_tool_cache", {})
    cached = check_tool_dedup(cache, tool_name, tool_args)
    if cached is not None:
        if cached.get("success"):
            content = str(cached.get("data", ""))
        else:
            content = f"Error: {cached.get('error', '')}"
        return {
            "scratchpad": [cached],
            "step_count": state.get("step_count", 0) + 1,
            "status": "reflecting",
            "messages": [
                Message(role="tool", name=tool_name, content=f"[cached] {content}")
            ],
        }

    # Look up tool
    try:
        tool = registry.get(tool_name)
    except KeyError:
        return {
            "status": "reflecting",
            "scratchpad": [{"success": False, "error": f"Unknown tool: {tool_name}"}],
            "step_count": state.get("step_count", 0) + 1,
            "tool_failure_count": current_failure_count + 1,
        }

    # Confirmation timeout check (on resume)
    if state.get("confirmation_pending") is not None:
        pending_since = state.get("confirmation_pending_since")
        if pending_since is not None:
            elapsed = time.time() - pending_since
            if elapsed > _CONFIRMATION_TIMEOUT_SECONDS:
                return {
                    "confirmation_pending": None,
                    "confirmation_pending_since": None,
                    "status": "synthesizing",
                    "tool_failure_count": current_failure_count + 1,
                    "scratchpad": [
                        {
                            "success": False,
                            "error": "Confirmation timed out after 5 minutes",
                        }
                    ],
                    "step_count": state.get("step_count", 0) + 1,
                }

    # Confirmation gate for non-read-only tools
    if not tool.read_only and state.get("confirmation_pending") is None:
        return {
            "confirmation_pending": {"tool": tool_name, "args": tool_args},
            "confirmation_pending_since": time.time(),
            "status": "executing",
        }

    # Execute via registry
    result = await registry.execute(tool_name, tool_args)

    # User rejection → re-plan, not failure
    if not result.success and result.requires_confirmation:
        return {
            "confirmation_pending": None,
            "confirmation_pending_since": None,
            "status": "planning",
            "scratchpad": [tool_result_to_dict(result)],
            "step_count": state.get("step_count", 0) + 1,
            "messages": [
                Message(
                    role="tool",
                    name=tool_name,
                    content="User rejected this action. Re-planning.",
                )
            ],
        }

    # Retry if retryable
    if not result.success and result.retryable:
        await asyncio.sleep(2)
        result = await registry.execute(tool_name, tool_args)

    result_dict = tool_result_to_dict(result)

    # Store in dedup cache
    new_cache = dict(cache)
    store_tool_result(new_cache, tool_name, tool_args, result_dict)

    # Failure counting and forced synthesis
    new_failure_count = current_failure_count
    next_status = "reflecting"

    if not result.success:
        new_failure_count += 1
        if new_failure_count >= 2:
            next_status = "synthesizing"

    content = str(result.data) if result.success else f"Error: {result.error}"

    return {
        "scratchpad": [result_dict],
        "step_count": state.get("step_count", 0) + 1,
        "confirmation_pending": None,
        "confirmation_pending_since": None,
        "_tool_cache": new_cache,
        "status": next_status,
        "tool_failure_count": new_failure_count,
        "messages": [Message(role="tool", name=tool_name, content=content)],
    }
