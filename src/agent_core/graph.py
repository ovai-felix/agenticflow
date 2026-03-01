"""Build the LangGraph state graph."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agent_core.llm.base import LLMBackend
from agent_core.nodes.clarify import clarify_node
from agent_core.nodes.executor import executor_node
from agent_core.nodes.planner import planner_node
from agent_core.nodes.reflector import reflector_node
from agent_core.nodes.synthesizer import synthesizer_node
from agent_core.state import AgentState
from agent_tools import ToolRegistry

try:
    from agent_trace.wrappers import traced_node
except ImportError:

    def traced_node(name: str, fn: Any) -> Any:  # type: ignore[misc]
        return fn

_PROVIDER_TO_SCHEMA_FORMAT = {
    "claude": "anthropic",
    "gpt4o": "openai",
    "llama3": "ollama",
}


def _route_after_planner(state: AgentState) -> str:
    status = state.get("status", "planning")
    if status == "executing":
        return "executor"
    if status == "clarifying":
        return "clarify"
    return "synthesizer"


def _route_after_executor(state: AgentState) -> str:
    if state.get("confirmation_pending") is not None:
        return END  # Pause for confirmation; caller resumes
    return "reflector"


def _route_after_reflector(state: AgentState) -> str:
    if state.get("status") == "synthesizing":
        return "synthesizer"
    return "planner"


def build_graph(
    llm: LLMBackend,
    registry: ToolRegistry,
    checkpointer: Any | None = None,
) -> Any:
    """Construct and compile the agent state graph."""
    schema_format = _PROVIDER_TO_SCHEMA_FORMAT.get(llm.provider_name, "openai")
    tool_schemas = registry.get_schemas(schema_format)

    # Bind dependencies into node functions via closures
    async def _planner(state: AgentState) -> dict[str, Any]:
        return await planner_node(state, llm, tool_schemas)

    async def _executor(state: AgentState) -> dict[str, Any]:
        return await executor_node(state, registry)

    async def _reflector(state: AgentState) -> dict[str, Any]:
        return await reflector_node(state, llm)

    async def _clarify(state: AgentState) -> dict[str, Any]:
        return await clarify_node(state)

    async def _synthesizer(state: AgentState) -> dict[str, Any]:
        return await synthesizer_node(state, llm)

    graph = StateGraph(AgentState)

    graph.add_node("planner", traced_node("planner", _planner))
    graph.add_node("executor", traced_node("executor", _executor))
    graph.add_node("reflector", traced_node("reflector", _reflector))
    graph.add_node("clarify", traced_node("clarify", _clarify))
    graph.add_node("synthesizer", traced_node("synthesizer", _synthesizer))

    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", _route_after_planner)
    graph.add_conditional_edges("executor", _route_after_executor)
    graph.add_conditional_edges("reflector", _route_after_reflector)
    graph.add_edge("clarify", END)
    graph.add_edge("synthesizer", END)

    cp = checkpointer or MemorySaver()
    return graph.compile(checkpointer=cp)
