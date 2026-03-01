"""Tests for agent_core/nodes/ — each node in isolation with mocked LLM."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

from agent_core.llm.base import LLMResponse
from agent_core.nodes.clarify import clarify_node
from agent_core.nodes.executor import executor_node
from agent_core.nodes.planner import planner_node
from agent_core.nodes.reflector import reflector_node
from agent_core.nodes.synthesizer import synthesizer_node
from agent_core.state import ToolCall, make_initial_state
from agent_tools import AutoApproveHandler, ToolLogger, ToolRegistry
from agent_tools.tools.file_reader import FileReaderTool


def _mock_llm(content: str = "", tool_calls: list | None = None) -> AsyncMock:
    mock = AsyncMock()
    mock.provider_name = "claude"
    mock.chat.return_value = LLMResponse(
        content=content,
        tool_calls=tool_calls or [],
        input_tokens=100,
        output_tokens=50,
        model="test",
    )
    # get_cost is sync, not async — use a regular function
    mock.get_cost = lambda inp, out: 0.001
    return mock


class TestPlannerNode:
    async def test_tool_call_decision(self):
        plan = '{"action": "tool_call", "tool": "web_search", "args": {"query": "test"}}'
        llm = _mock_llm(content=plan)
        state = make_initial_state("Search for test")
        result = await planner_node(state, llm, tool_schemas=[])
        assert result["status"] == "executing"
        plan = json.loads(result["current_plan"])
        assert plan["action"] == "tool_call"

    async def test_synthesize_decision(self):
        llm = _mock_llm(content='{"action": "synthesize"}')
        state = make_initial_state("What is 2+2?")
        result = await planner_node(state, llm, tool_schemas=[])
        assert result["status"] == "synthesizing"

    async def test_clarify_decision(self):
        llm = _mock_llm(content='{"action": "clarify", "question": "What do you mean?"}')
        state = make_initial_state("Do the thing")
        result = await planner_node(state, llm, tool_schemas=[])
        assert result["status"] == "clarifying"

    async def test_native_tool_call(self):
        tc = ToolCall(id="call_1", name="web_search", args={"query": "test"})
        llm = _mock_llm(content="", tool_calls=[tc])
        state = make_initial_state("Search")
        result = await planner_node(state, llm, tool_schemas=[])
        assert result["status"] == "executing"
        plan = json.loads(result["current_plan"])
        assert plan["tool"] == "web_search"

    async def test_force_synthesis_at_max_steps(self):
        llm = _mock_llm()
        state = make_initial_state("test")
        state["step_count"] = 5
        result = await planner_node(state, llm, tool_schemas=[])
        assert result["status"] == "synthesizing"
        # LLM should not be called
        llm.chat.assert_not_called()

    async def test_force_synthesis_over_token_budget(self):
        llm = _mock_llm()
        state = make_initial_state("test")
        state["total_tokens"] = 60000
        result = await planner_node(state, llm, tool_schemas=[])
        assert result["status"] == "synthesizing"
        llm.chat.assert_not_called()

    async def test_cycle_detection(self):
        plan = '{"action": "tool_call", "tool": "web_search", "args": {"query": "test"}}'
        llm = _mock_llm(content=plan)
        state = make_initial_state("test")
        state["_previous_plan"] = json.dumps(json.loads(plan), sort_keys=True)
        result = await planner_node(state, llm, tool_schemas=[])
        assert result["status"] == "synthesizing"

    async def test_token_tracking(self):
        llm = _mock_llm(content='{"action": "synthesize"}')
        state = make_initial_state("test")
        state["total_tokens"] = 100
        result = await planner_node(state, llm, tool_schemas=[])
        assert result["total_tokens"] == 250  # 100 + 100 + 50
        assert result["total_cost"] > 0


class TestExecutorNode:
    async def test_execute_tool(self, tmp_dir, fixtures_dir, sample_txt):
        registry = ToolRegistry(
            confirmation_handler=AutoApproveHandler(), tool_logger=ToolLogger()
        )
        registry.register(FileReaderTool(root_dir=str(fixtures_dir)))

        state = make_initial_state("read file")
        state["current_plan"] = json.dumps(
            {"action": "tool_call", "tool": "file_reader", "args": {"file_path": "sample.txt"}}
        )

        result = await executor_node(state, registry)
        assert result["status"] == "reflecting"
        assert result["step_count"] == 1
        assert len(result["scratchpad"]) == 1
        assert result["scratchpad"][0]["success"] is True

    async def test_dedup_returns_cached(self, fixtures_dir, sample_txt):
        registry = ToolRegistry(
            confirmation_handler=AutoApproveHandler(), tool_logger=ToolLogger()
        )
        registry.register(FileReaderTool(root_dir=str(fixtures_dir)))

        cached_result = {"success": True, "data": {"content": "cached"}}
        from agent_core.safety import make_cache_key

        key = make_cache_key("file_reader", {"file_path": "sample.txt"})

        state = make_initial_state("read file")
        state["current_plan"] = json.dumps(
            {"action": "tool_call", "tool": "file_reader", "args": {"file_path": "sample.txt"}}
        )
        state["_tool_cache"] = {key: cached_result}

        result = await executor_node(state, registry)
        assert result["status"] == "reflecting"
        assert "[cached]" in result["messages"][0]["content"]

    async def test_unknown_tool(self):
        registry = ToolRegistry(
            confirmation_handler=AutoApproveHandler(), tool_logger=ToolLogger()
        )
        state = make_initial_state("test")
        state["current_plan"] = json.dumps(
            {"action": "tool_call", "tool": "nonexistent", "args": {}}
        )
        result = await executor_node(state, registry)
        assert result["scratchpad"][0]["success"] is False

    async def test_confirmation_pending_for_write_tool(self, tmp_dir):
        from agent_tools.sandbox.executor import SandboxExecutor
        from agent_tools.tools.code_interpreter import CodeInterpreterTool

        registry = ToolRegistry(
            confirmation_handler=AutoApproveHandler(), tool_logger=ToolLogger()
        )
        registry.register(CodeInterpreterTool(sandbox=SandboxExecutor(output_dir=tmp_dir)))

        state = make_initial_state("run code")
        state["current_plan"] = json.dumps(
            {"action": "tool_call", "tool": "code_interpreter", "args": {"code": "print(1)"}}
        )

        result = await executor_node(state, registry)
        # First call should set confirmation_pending
        assert result["confirmation_pending"] is not None
        assert result["status"] == "executing"


class TestReflectorNode:
    async def test_needs_more_steps(self):
        llm = _mock_llm(
            content=json.dumps({
                "working_memory": "Found some results about X",
                "structured_data": {"key": "value"},
                "needs_more_steps": True,
                "reasoning": "Need more info",
            })
        )
        state = make_initial_state("test")
        state["step_count"] = 1
        state["scratchpad"] = [{"success": True, "data": {"results": []}}]

        result = await reflector_node(state, llm)
        assert result["status"] == "planning"
        assert result["working_memory"] == "Found some results about X"

    async def test_enough_info(self):
        llm = _mock_llm(
            content=json.dumps({
                "working_memory": "Complete findings",
                "structured_data": {},
                "needs_more_steps": False,
                "reasoning": "Enough info",
            })
        )
        state = make_initial_state("test")
        state["step_count"] = 1
        state["scratchpad"] = [{"success": True, "data": {}}]

        result = await reflector_node(state, llm)
        assert result["status"] == "synthesizing"

    async def test_force_synthesis_at_budget(self):
        llm = _mock_llm()
        state = make_initial_state("test")
        state["step_count"] = 5

        result = await reflector_node(state, llm)
        assert result["status"] == "synthesizing"
        llm.chat.assert_not_called()


class TestClarifyNode:
    async def test_extracts_question(self):
        state = make_initial_state("Do the thing")
        state["current_plan"] = json.dumps(
            {"action": "clarify", "question": "Which thing?"}
        )

        result = await clarify_node(state)
        assert result["status"] == "clarifying"
        assert result["messages"][0]["role"] == "assistant"
        assert result["messages"][0]["content"] == "Which thing?"
        assert result["step_count"] == 1

    async def test_default_question(self):
        state = make_initial_state("test")
        state["current_plan"] = json.dumps({"action": "clarify"})

        result = await clarify_node(state)
        assert "clarify" in result["messages"][0]["content"].lower()


class TestSynthesizerNode:
    async def test_produces_final_answer(self):
        llm = _mock_llm(content="# Final Answer\n\nThe answer is 42.")
        state = make_initial_state("What is the meaning of life?")
        state["working_memory"] = "The answer to everything is 42"
        state["structured_data"] = {"answer": 42}

        result = await synthesizer_node(state, llm)
        assert result["status"] == "done"
        assert result["final_answer"] == "# Final Answer\n\nThe answer is 42."
        assert result["total_tokens"] > 0
