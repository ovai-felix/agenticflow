"""End-to-end graph integration tests with mocked LLM."""

from __future__ import annotations

import json

import pytest

from agent_core.graph import build_graph
from agent_core.llm.base import LLMBackend, LLMResponse
from agent_core.state import Message, make_initial_state
from agent_tools import AutoApproveHandler, ToolLogger, ToolRegistry
from agent_tools.sandbox.executor import SandboxExecutor
from agent_tools.tools.code_interpreter import CodeInterpreterTool
from agent_tools.tools.file_reader import FileReaderTool
from agent_tools.tools.web_search import WebSearchTool


class MockLLMBackend(LLMBackend):
    """Controllable mock LLM for integration tests."""

    def __init__(self) -> None:
        self._responses: list[LLMResponse] = []
        self._call_count = 0

    def add_response(self, content: str = "", tool_calls: list | None = None) -> None:
        self._responses.append(
            LLMResponse(
                content=content,
                tool_calls=tool_calls or [],
                input_tokens=100,
                output_tokens=50,
                model="mock",
            )
        )

    @property
    def provider_name(self) -> str:
        return "claude"

    async def chat(self, messages: list[Message], tools: list | None = None) -> LLMResponse:
        if self._call_count < len(self._responses):
            resp = self._responses[self._call_count]
            self._call_count += 1
            return resp
        # Default: synthesize
        return LLMResponse(
            content='{"action": "synthesize"}',
            input_tokens=50,
            output_tokens=25,
            model="mock",
        )

    def get_cost(self, input_tokens: int, output_tokens: int) -> float:
        return 0.001


@pytest.fixture
def mock_llm():
    return MockLLMBackend()


@pytest.fixture
def test_registry(tmp_dir, fixtures_dir):
    registry = ToolRegistry(
        confirmation_handler=AutoApproveHandler(), tool_logger=ToolLogger()
    )
    registry.register(FileReaderTool(root_dir=str(fixtures_dir)))
    registry.register(WebSearchTool(api_key="test-key"))
    registry.register(CodeInterpreterTool(sandbox=SandboxExecutor(output_dir=tmp_dir)))
    return registry


class TestGraphSimpleQuery:
    async def test_direct_synthesis(self, mock_llm, test_registry):
        """Planner decides to synthesize immediately."""
        # Planner response: synthesize
        mock_llm.add_response(content='{"action": "synthesize"}')
        # Synthesizer response: final answer
        mock_llm.add_response(content="The answer is 42.")

        graph = build_graph(mock_llm, test_registry)
        state = make_initial_state("What is the meaning of life?")
        result = await graph.ainvoke(state, config={"configurable": {"thread_id": "test-1"}})

        assert result["status"] == "done"
        assert result["final_answer"] == "The answer is 42."


class TestGraphWithToolCall:
    async def test_single_tool_call(self, mock_llm, test_registry, sample_txt):
        """Planner calls file_reader, reflector says enough, synthesizer answers."""
        # Planner: call file_reader
        mock_llm.add_response(
            content=json.dumps({
                "action": "tool_call",
                "tool": "file_reader",
                "args": {"file_path": "sample.txt"},
            })
        )
        # Reflector: enough info
        mock_llm.add_response(
            content=json.dumps({
                "working_memory": "File contains sample text content",
                "structured_data": {"file": "sample.txt"},
                "needs_more_steps": False,
                "reasoning": "Got the file content",
            })
        )
        # Synthesizer: final answer
        mock_llm.add_response(content="The file says: Hello, this is a sample.")

        graph = build_graph(mock_llm, test_registry)
        state = make_initial_state("Read sample.txt")
        result = await graph.ainvoke(state, config={"configurable": {"thread_id": "test-2"}})

        assert result["status"] == "done"
        assert result["final_answer"] is not None
        assert result["step_count"] == 1
        assert len(result.get("scratchpad", [])) == 1


class TestGraphMaxSteps:
    async def test_max_steps_enforced(self, mock_llm, test_registry, sample_txt):
        """Verify synthesis is forced after max_steps."""
        # Add tool call responses that the planner keeps wanting more
        for _ in range(10):
            mock_llm.add_response(
                content=json.dumps({
                    "action": "tool_call",
                    "tool": "file_reader",
                    "args": {"file_path": "sample.txt"},
                })
            )
            # Reflector always wants more
            mock_llm.add_response(
                content=json.dumps({
                    "working_memory": "Still looking...",
                    "structured_data": {},
                    "needs_more_steps": True,
                    "reasoning": "Need more info",
                })
            )

        # Final synthesis answer
        mock_llm.add_response(content="Forced synthesis answer.")

        graph = build_graph(mock_llm, test_registry)
        state = make_initial_state("Keep searching", max_steps=3)
        result = await graph.ainvoke(state, config={"configurable": {"thread_id": "test-3"}})

        assert result["status"] == "done"
        assert result["step_count"] <= 3


class TestGraphClarification:
    async def test_clarify_pauses_graph(self, mock_llm, test_registry):
        """Planner asks for clarification, graph pauses."""
        mock_llm.add_response(
            content=json.dumps({
                "action": "clarify",
                "question": "What topic are you interested in?",
            })
        )

        graph = build_graph(mock_llm, test_registry)
        state = make_initial_state("Tell me about it")
        result = await graph.ainvoke(state, config={"configurable": {"thread_id": "test-4"}})

        assert result["status"] == "clarifying"
        # The last message should be the clarification question
        assistant_msgs = [m for m in result["messages"] if m.get("role") == "assistant"]
        assert len(assistant_msgs) >= 1
        assert "topic" in assistant_msgs[-1]["content"].lower()


class TestGraphSchemas:
    def test_builds_with_all_tools(self, mock_llm, test_registry):
        """Verify graph builds without errors."""
        graph = build_graph(mock_llm, test_registry)
        assert graph is not None
