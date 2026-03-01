"""Integration tests: tracing through SessionManager.run_turn()."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock

from agent_core.llm.base import LLMResponse
from agent_memory.models import SessionRecord
from agent_memory.session_manager import SessionManager
from agent_tools import ToolRegistry
from agent_trace.store import TraceStore


def _mock_llm_for_integration() -> AsyncMock:
    """Create a mock LLM that produces a synthesize plan then a final answer."""
    mock = AsyncMock()
    mock.provider_name = "claude"
    # First call: planner returns synthesize
    # Second call: synthesizer returns answer
    mock.chat.side_effect = [
        LLMResponse(
            content='{"action": "synthesize"}',
            tool_calls=[],
            input_tokens=100,
            output_tokens=50,
            model="test",
        ),
        LLMResponse(
            content="The answer is 42.",
            tool_calls=[],
            input_tokens=80,
            output_tokens=30,
            model="test",
        ),
    ]
    mock.get_cost = lambda inp, out: 0.001
    return mock


class TestTraceIntegration:
    async def test_run_turn_produces_trace(self, tmp_path):
        """run_turn creates a trace with spans and returns trace_id."""
        store = AsyncMock()
        now = datetime.now(tz=UTC)
        record = SessionRecord(
            session_id="test-session",
            created_at=now,
            updated_at=now,
            llm_provider="claude",
        )
        store.load = AsyncMock(return_value=record)
        store.save = AsyncMock()

        llm = _mock_llm_for_integration()
        registry = ToolRegistry()
        trace_store = TraceStore(json_dir=tmp_path)

        manager = SessionManager(
            store, llm, registry,
            trace_store=trace_store,
        )

        result = await manager.run_turn("test-session", "What is 6*7?")

        # Should have trace_id in result
        assert result["trace_id"] is not None
        assert isinstance(result["trace_id"], str)
        assert len(result["trace_id"]) == 32

        # Should have cost_warnings (empty for this small query)
        assert isinstance(result["cost_warnings"], list)

        # Trace should be persisted
        loaded = await trace_store.load(result["trace_id"])
        assert loaded is not None
        assert loaded.query == "What is 6*7?"
        assert loaded.status == "completed"
        assert len(loaded.spans) > 0  # At least planner + synthesizer

    async def test_run_turn_without_trace_store(self):
        """run_turn works without trace_store (backward compatible)."""
        store = AsyncMock()
        now = datetime.now(tz=UTC)
        record = SessionRecord(
            session_id="test-session",
            created_at=now,
            updated_at=now,
            llm_provider="claude",
        )
        store.load = AsyncMock(return_value=record)
        store.save = AsyncMock()

        llm = _mock_llm_for_integration()
        registry = ToolRegistry()

        manager = SessionManager(store, llm, registry)
        result = await manager.run_turn("test-session", "What is 6*7?")

        # Should still work, trace_id will be present (trace is created even without store)
        assert result["trace_id"] is not None
        assert result["final_answer"] is not None

    async def test_cost_warning_in_trace(self, tmp_path):
        """Cost warning fires when cost exceeds threshold."""
        store = AsyncMock()
        now = datetime.now(tz=UTC)
        record = SessionRecord(
            session_id="s1",
            created_at=now,
            updated_at=now,
            llm_provider="claude",
        )
        store.load = AsyncMock(return_value=record)
        store.save = AsyncMock()

        # Create LLM that returns high token counts to trigger cost
        llm = AsyncMock()
        llm.provider_name = "claude"
        llm.chat.side_effect = [
            LLMResponse(
                content='{"action": "synthesize"}',
                tool_calls=[],
                input_tokens=100,
                output_tokens=50,
                model="test",
            ),
            LLMResponse(
                content="Answer",
                tool_calls=[],
                input_tokens=80,
                output_tokens=30,
                model="test",
            ),
        ]
        # Return very high cost to trigger alert
        llm.get_cost = lambda inp, out: 1.0

        registry = ToolRegistry()
        trace_store = TraceStore(json_dir=tmp_path)

        manager = SessionManager(
            store, llm, registry,
            trace_store=trace_store,
            cost_threshold=0.10,
        )

        result = await manager.run_turn("s1", "expensive query")

        assert len(result["cost_warnings"]) > 0
        assert "COST ALERT" in result["cost_warnings"][0]
