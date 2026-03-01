"""Agent state schema for LangGraph."""

from __future__ import annotations

import operator
from dataclasses import asdict
from typing import Annotated, Any, Literal, Required, TypedDict

from agent_tools.base import ToolResult


class ToolCall(TypedDict):
    """A tool invocation requested by the LLM."""

    id: str
    name: str
    args: dict[str, Any]


class Message(TypedDict, total=False):
    """Canonical message format across all LLM backends."""

    role: Required[Literal["system", "user", "assistant", "tool"]]
    content: str
    tool_calls: list[ToolCall]
    tool_call_id: str
    name: str


def _latest_value(existing: Any, new: Any) -> Any:
    """Reducer: latest value wins."""
    return new


def _merge_dict(existing: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Reducer: merge dicts, new keys overwrite existing."""
    merged = dict(existing) if existing else {}
    merged.update(new)
    return merged


class AgentState(TypedDict, total=False):
    """LangGraph state schema for the agent reasoning loop."""

    messages: Annotated[list[Message], operator.add]
    scratchpad: Annotated[list[dict[str, Any]], operator.add]
    working_memory: Annotated[str, _latest_value]
    structured_data: Annotated[dict[str, Any], _merge_dict]
    current_plan: Annotated[str, _latest_value]
    step_count: Annotated[int, _latest_value]
    max_steps: Annotated[int, _latest_value]
    total_tokens: Annotated[int, _latest_value]
    total_cost: Annotated[float, _latest_value]
    final_answer: Annotated[str | None, _latest_value]
    status: Annotated[
        Literal[
            "planning",
            "executing",
            "reflecting",
            "clarifying",
            "synthesizing",
            "done",
            "error",
        ],
        _latest_value,
    ]
    llm_provider: Annotated[str, _latest_value]
    confirmation_pending: Annotated[dict[str, Any] | None, _latest_value]
    # Error handling / robustness
    tool_failure_count: Annotated[int, _latest_value]
    confirmation_pending_since: Annotated[float | None, _latest_value]
    # Internal safety tracking
    _previous_plan: Annotated[str | None, _latest_value]
    _tool_cache: Annotated[dict[str, Any], _merge_dict]


def tool_result_to_dict(result: ToolResult) -> dict[str, Any]:
    """Convert a ToolResult to a serializable dict for the scratchpad."""
    return asdict(result)


def make_initial_state(
    query: str,
    llm_provider: str = "claude",
    max_steps: int = 5,
) -> AgentState:
    """Create the initial state for a new agent run."""
    return AgentState(
        messages=[Message(role="user", content=query)],
        scratchpad=[],
        working_memory="",
        structured_data={},
        current_plan="",
        step_count=0,
        max_steps=max_steps,
        total_tokens=0,
        total_cost=0.0,
        final_answer=None,
        status="planning",
        llm_provider=llm_provider,
        confirmation_pending=None,
        tool_failure_count=0,
        confirmation_pending_since=None,
        _previous_plan=None,
        _tool_cache={},
    )
