"""Robustness tests: retries, timeouts, error handling, and graceful degradation."""

from __future__ import annotations

import asyncio
import json
import time
from unittest.mock import AsyncMock, patch

from agent_core.errors import LLMContextOverflowError
from agent_core.llm.base import LLMResponse
from agent_core.llm.convert import _repair_json
from agent_core.nodes.executor import _CONFIRMATION_TIMEOUT_SECONDS, executor_node
from agent_core.nodes.planner import planner_node
from agent_core.nodes.reflector import reflector_node
from agent_core.nodes.synthesizer import synthesizer_node
from agent_core.state import make_initial_state
from agent_tools import ToolRegistry
from agent_tools.base import Tool, ToolCategory, ToolParameter, ToolResult

# ── Helpers ───────────────────────────────────────────────────────────────────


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
    mock.get_cost = lambda inp, out: 0.001
    return mock


class _FakeTool(Tool):
    """A simple fake tool for testing."""

    def __init__(
        self,
        name: str = "fake_tool",
        *,
        read_only: bool = True,
        timeout: float = 30.0,
    ) -> None:
        self._name = name
        self._read_only = read_only
        self._timeout = timeout
        self.execute_fn: AsyncMock = AsyncMock(
            return_value=ToolResult(success=True, data="ok")
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return "A fake tool for testing"

    @property
    def parameters(self) -> list[ToolParameter]:
        return [ToolParameter(name="input", type="string", description="input")]

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.SEARCH

    @property
    def read_only(self) -> bool:
        return self._read_only

    @property
    def timeout_seconds(self) -> float:
        return self._timeout

    async def execute(self, **kwargs) -> ToolResult:
        return await self.execute_fn(**kwargs)


def _registry_with_tool(tool: _FakeTool) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(tool)
    return registry


# ── TestToolRetry ─────────────────────────────────────────────────────────────


class TestToolRetry:
    async def test_retryable_tool_retried_once(self):
        """A retryable failure is retried once in executor."""
        tool = _FakeTool()
        fail_result = ToolResult(
            success=False, error="transient", retryable=True
        )
        ok_result = ToolResult(success=True, data="recovered")
        tool.execute_fn.side_effect = [fail_result, ok_result]

        registry = _registry_with_tool(tool)
        state = make_initial_state("test")
        state["current_plan"] = json.dumps(
            {"action": "tool_call", "tool": "fake_tool", "args": {"input": "x"}}
        )

        with patch("agent_core.nodes.executor.asyncio.sleep", new_callable=AsyncMock):
            result = await executor_node(state, registry)

        assert result["status"] == "reflecting"
        assert result["scratchpad"][0]["success"] is True

    async def test_non_retryable_not_retried(self):
        """Non-retryable failures are not retried."""
        tool = _FakeTool()
        fail_result = ToolResult(
            success=False, error="permanent", retryable=False
        )
        tool.execute_fn.return_value = fail_result

        registry = _registry_with_tool(tool)
        state = make_initial_state("test")
        state["current_plan"] = json.dumps(
            {"action": "tool_call", "tool": "fake_tool", "args": {"input": "x"}}
        )

        result = await executor_node(state, registry)

        assert result["scratchpad"][0]["success"] is False
        # execute called exactly once (via run, not directly)
        assert tool.execute_fn.call_count == 1

    async def test_retryable_still_fails(self):
        """Retryable tool that fails on retry too passes error through."""
        tool = _FakeTool()
        fail = ToolResult(success=False, error="still broken", retryable=True)
        tool.execute_fn.return_value = fail

        registry = _registry_with_tool(tool)
        state = make_initial_state("test")
        state["current_plan"] = json.dumps(
            {"action": "tool_call", "tool": "fake_tool", "args": {"input": "x"}}
        )

        with patch("agent_core.nodes.executor.asyncio.sleep", new_callable=AsyncMock):
            result = await executor_node(state, registry)

        assert result["scratchpad"][0]["success"] is False
        assert result["tool_failure_count"] == 1


# ── TestMultipleToolFailures ──────────────────────────────────────────────────


class TestMultipleToolFailures:
    async def test_two_failures_force_synthesis(self):
        """Two consecutive tool failures force synthesizing status."""
        tool = _FakeTool()
        tool.execute_fn.return_value = ToolResult(
            success=False, error="broken"
        )

        registry = _registry_with_tool(tool)
        state = make_initial_state("test")
        state["tool_failure_count"] = 1  # Already had one failure
        state["current_plan"] = json.dumps(
            {"action": "tool_call", "tool": "fake_tool", "args": {"input": "x"}}
        )

        result = await executor_node(state, registry)

        assert result["tool_failure_count"] == 2
        assert result["status"] == "synthesizing"

    async def test_disclaimer_in_synthesizer(self):
        """Synthesizer adds disclaimer when tool_failure_count >= 1."""
        llm = _mock_llm(content="Here is my answer.")
        state = make_initial_state("test")
        state["tool_failure_count"] = 1

        await synthesizer_node(state, llm)

        # The prompt should have included the disclaimer
        call_args = llm.chat.call_args[0][0]
        system_msg = call_args[0]
        assert "tool calls failed" in system_msg["content"].lower() or \
               "incomplete" in system_msg["content"].lower()


# ── TestLLMMalformedOutput ────────────────────────────────────────────────────


class TestLLMMalformedOutput:
    async def test_parse_error_triggers_reprompt(self):
        """Malformed planner output triggers a re-prompt to the LLM."""
        llm = AsyncMock()
        llm.provider_name = "claude"
        # First call: garbage; second call: valid JSON
        llm.chat.side_effect = [
            LLMResponse(
                content="I think we should search",
                tool_calls=[],
                input_tokens=100,
                output_tokens=50,
                model="test",
            ),
            LLMResponse(
                content='{"action": "synthesize"}',
                tool_calls=[],
                input_tokens=100,
                output_tokens=50,
                model="test",
            ),
        ]
        llm.get_cost = lambda inp, out: 0.001

        state = make_initial_state("test")
        result = await planner_node(state, llm, tool_schemas=[])

        assert llm.chat.call_count == 2
        assert result["status"] == "synthesizing"

    async def test_double_parse_error_forces_synthesis(self):
        """Two parse errors in a row force synthesis fallback."""
        llm = AsyncMock()
        llm.provider_name = "claude"
        llm.chat.return_value = LLMResponse(
            content="still garbage",
            tool_calls=[],
            input_tokens=100,
            output_tokens=50,
            model="test",
        )
        llm.get_cost = lambda inp, out: 0.001

        state = make_initial_state("test")
        result = await planner_node(state, llm, tool_schemas=[])

        plan = json.loads(result["current_plan"])
        assert plan["action"] == "synthesize"
        assert plan["reason"] == "parse_failure"


# ── TestContextOverflow ───────────────────────────────────────────────────────


class TestContextOverflow:
    async def test_planner_overflow_truncates_and_retries(self):
        """Planner truncates messages on overflow and retries."""
        llm = AsyncMock()
        llm.provider_name = "claude"
        llm.chat.side_effect = [
            LLMContextOverflowError("too long"),
            LLMResponse(
                content='{"action": "synthesize"}',
                tool_calls=[],
                input_tokens=50,
                output_tokens=25,
                model="test",
            ),
        ]
        llm.get_cost = lambda inp, out: 0.001

        state = make_initial_state("test")
        result = await planner_node(state, llm, tool_schemas=[])

        assert llm.chat.call_count == 2
        assert result["status"] == "synthesizing"

    async def test_planner_double_overflow_forces_synthesis(self):
        """Double overflow in planner forces synthesis."""
        llm = AsyncMock()
        llm.provider_name = "claude"
        llm.chat.side_effect = LLMContextOverflowError("too long")
        llm.get_cost = lambda inp, out: 0.001

        state = make_initial_state("test")
        result = await planner_node(state, llm, tool_schemas=[])

        assert result["status"] == "synthesizing"
        assert "overflow" in result.get("working_memory", "").lower()

    async def test_reflector_overflow_skips_to_synthesis(self):
        """Reflector overflow falls back to synthesizing."""
        llm = AsyncMock()
        llm.provider_name = "claude"
        llm.chat.side_effect = LLMContextOverflowError("too long")
        llm.get_cost = lambda inp, out: 0.001

        state = make_initial_state("test")
        result = await reflector_node(state, llm)

        assert result["status"] == "synthesizing"
        assert "overflow" in result.get("working_memory", "").lower()

    async def test_synthesizer_overflow_returns_working_memory(self):
        """Synthesizer double overflow returns working_memory as answer."""
        llm = AsyncMock()
        llm.provider_name = "claude"
        llm.chat.side_effect = LLMContextOverflowError("too long")
        llm.get_cost = lambda inp, out: 0.001

        state = make_initial_state("test")
        state["working_memory"] = "Partial findings about weather."

        result = await synthesizer_node(state, llm)

        assert result["status"] == "done"
        assert "Partial findings about weather" in result["final_answer"]
        assert "context overflow" in result["final_answer"].lower()


# ── TestJsonRepair ────────────────────────────────────────────────────────────


class TestJsonRepair:
    def test_python_true_false_none(self):
        result = _repair_json("{'key': True, 'val': None, 'ok': False}")
        assert result == {"key": True, "val": None, "ok": False}

    def test_single_quoted_strings(self):
        result = _repair_json("{'name': 'hello', 'count': 42}")
        assert result["name"] == "hello"

    def test_trailing_comma(self):
        result = _repair_json('{"a": 1, "b": 2,}')
        assert result == {"a": 1, "b": 2}

    def test_truncated_json(self):
        result = _repair_json('{"key": "value", "nested": {"inner": 1')
        assert result.get("key") == "value"

    def test_valid_json_passes_through(self):
        result = _repair_json('{"action": "synthesize"}')
        assert result == {"action": "synthesize"}

    def test_completely_invalid_returns_empty(self):
        result = _repair_json("not json at all")
        assert result == {}


# ── TestConfirmationTimeout ───────────────────────────────────────────────────


class TestConfirmationTimeout:
    async def test_confirmation_timeout_after_5_minutes(self):
        """Confirmation pending > 5 min triggers auto-cancel."""
        tool = _FakeTool(read_only=False)
        registry = _registry_with_tool(tool)

        state = make_initial_state("test")
        state["current_plan"] = json.dumps(
            {"action": "tool_call", "tool": "fake_tool", "args": {"input": "x"}}
        )
        state["confirmation_pending"] = {
            "tool": "fake_tool",
            "args": {"input": "x"},
        }
        state["confirmation_pending_since"] = (
            time.time() - _CONFIRMATION_TIMEOUT_SECONDS - 10
        )

        result = await executor_node(state, registry)

        assert result["status"] == "synthesizing"
        assert result["confirmation_pending"] is None
        assert result["tool_failure_count"] == 1

    async def test_no_early_timeout(self):
        """Confirmation within 5 min does not timeout."""
        tool = _FakeTool(read_only=False)
        tool.execute_fn.return_value = ToolResult(success=True, data="done")
        registry = _registry_with_tool(tool)

        state = make_initial_state("test")
        state["current_plan"] = json.dumps(
            {"action": "tool_call", "tool": "fake_tool", "args": {"input": "x"}}
        )
        state["confirmation_pending"] = {
            "tool": "fake_tool",
            "args": {"input": "x"},
        }
        state["confirmation_pending_since"] = time.time() - 60  # 1 min ago

        result = await executor_node(state, registry)

        # Should execute (not timeout)
        assert result["status"] == "reflecting"
        assert result["scratchpad"][0]["success"] is True


# ── TestConfirmationRejection ─────────────────────────────────────────────────


class TestConfirmationRejection:
    async def test_rejection_replans_not_fails(self):
        """User rejection sends agent back to planning, not failure."""
        tool = _FakeTool(read_only=False)
        tool.execute_fn.return_value = ToolResult(
            success=False,
            error="User rejected",
            requires_confirmation=True,
        )
        registry = _registry_with_tool(tool)

        state = make_initial_state("test")
        state["current_plan"] = json.dumps(
            {"action": "tool_call", "tool": "fake_tool", "args": {"input": "x"}}
        )
        state["confirmation_pending"] = {
            "tool": "fake_tool",
            "args": {"input": "x"},
        }
        state["confirmation_pending_since"] = time.time()

        result = await executor_node(state, registry)

        assert result["status"] == "planning"
        assert result["confirmation_pending"] is None


# ── TestPerToolTimeout ────────────────────────────────────────────────────────


class TestPerToolTimeout:
    async def test_tool_timeout_returns_error(self):
        """Tool.run() returns error on timeout with timed_out metadata."""
        tool = _FakeTool(timeout=0.01)  # Very short timeout

        async def slow_execute(**kwargs):
            await asyncio.sleep(10)
            return ToolResult(success=True, data="too late")

        tool.execute_fn.side_effect = slow_execute

        result = await tool.run(input="test")

        assert result.success is False
        assert "timed out" in result.error.lower()
        assert result.metadata.get("timed_out") is True

    async def test_tool_within_timeout_succeeds(self):
        """Tool that completes within timeout succeeds normally."""
        tool = _FakeTool(timeout=5.0)
        tool.execute_fn.return_value = ToolResult(success=True, data="fast")

        result = await tool.run(input="test")

        assert result.success is True
        assert result.data == "fast"

    def test_web_search_timeout_override(self):
        from agent_tools.tools.web_search import WebSearchTool

        tool = WebSearchTool()
        assert tool.timeout_seconds == 10.0

    def test_file_reader_timeout_override(self):
        from agent_tools.tools.file_reader import FileReaderTool

        tool = FileReaderTool()
        assert tool.timeout_seconds == 5.0

    def test_notification_timeout_override(self):
        from agent_tools.tools.notification import NotificationTool

        tool = NotificationTool()
        assert tool.timeout_seconds == 10.0


# ── TestPerQueryTimeout ───────────────────────────────────────────────────────


class TestPerQueryTimeout:
    async def test_query_timeout_returns_partial_answer(self):
        """90s query timeout returns partial answer with working memory."""
        from agent_memory.session_manager import SessionManager

        store = AsyncMock()
        llm = _mock_llm()
        registry = ToolRegistry()

        manager = SessionManager(store, llm, registry)

        # Mock session record
        from datetime import UTC, datetime

        from agent_memory.models import SessionRecord

        now = datetime.now(tz=UTC)
        record = SessionRecord(
            session_id="test-id",
            created_at=now,
            updated_at=now,
            llm_provider="claude",
        )
        store.load = AsyncMock(return_value=record)
        store.save = AsyncMock()

        # Mock graph that takes too long
        mock_graph = AsyncMock()

        async def slow_invoke(*args, **kwargs):
            await asyncio.sleep(100)
            return make_initial_state("test")

        mock_graph.ainvoke = slow_invoke
        manager._graph = mock_graph

        with patch.object(asyncio, "wait_for", side_effect=TimeoutError):
            result = await manager.run_turn("test-id", "slow query")

        assert result["final_answer"] is not None
        assert "timed out" in result["final_answer"].lower()


# ── TestEmptyToolResults ──────────────────────────────────────────────────────


class TestEmptyToolResults:
    async def test_empty_tool_result_handled(self):
        """Empty/None data in tool result doesn't crash executor."""
        tool = _FakeTool()
        tool.execute_fn.return_value = ToolResult(success=True, data=None)

        registry = _registry_with_tool(tool)
        state = make_initial_state("test")
        state["current_plan"] = json.dumps(
            {"action": "tool_call", "tool": "fake_tool", "args": {"input": "x"}}
        )

        result = await executor_node(state, registry)

        assert result["status"] == "reflecting"
        assert result["step_count"] == 1

    async def test_unknown_tool_increments_failure(self):
        """Unknown tool name increments failure count."""
        registry = ToolRegistry()
        state = make_initial_state("test")
        state["current_plan"] = json.dumps(
            {"action": "tool_call", "tool": "nonexistent", "args": {}}
        )

        result = await executor_node(state, registry)

        assert result["scratchpad"][0]["success"] is False
        assert result["tool_failure_count"] == 1
