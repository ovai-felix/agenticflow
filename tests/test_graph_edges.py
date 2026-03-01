"""Tests for graph routing functions."""

from __future__ import annotations

from agent_core.graph import (
    _route_after_executor,
    _route_after_planner,
    _route_after_reflector,
)
from agent_core.state import AgentState


class TestRouteAfterPlanner:
    def test_executing(self):
        state = AgentState(status="executing")
        assert _route_after_planner(state) == "executor"

    def test_clarifying(self):
        state = AgentState(status="clarifying")
        assert _route_after_planner(state) == "clarify"

    def test_synthesizing(self):
        state = AgentState(status="synthesizing")
        assert _route_after_planner(state) == "synthesizer"

    def test_default(self):
        state = AgentState(status="planning")
        assert _route_after_planner(state) == "synthesizer"


class TestRouteAfterExecutor:
    def test_confirmation_pending(self):
        state = AgentState(
            confirmation_pending={"tool": "code_interpreter", "args": {}},
            status="executing",
        )
        assert _route_after_executor(state) == "__end__"

    def test_no_confirmation(self):
        state = AgentState(confirmation_pending=None, status="reflecting")
        assert _route_after_executor(state) == "reflector"


class TestRouteAfterReflector:
    def test_synthesizing(self):
        state = AgentState(status="synthesizing")
        assert _route_after_reflector(state) == "synthesizer"

    def test_planning(self):
        state = AgentState(status="planning")
        assert _route_after_reflector(state) == "planner"
