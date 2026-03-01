"""Tests for agent_trace.comparison — ComparisonRunner with mock backends."""

from __future__ import annotations

from unittest.mock import AsyncMock

from agent_core.llm.base import LLMResponse
from agent_tools import ToolRegistry
from agent_trace.comparison import ComparisonRunner


def _make_mock_llm(provider: str) -> AsyncMock:
    """Create a mock LLM that synthesizes immediately."""
    mock = AsyncMock()
    mock.provider_name = provider
    mock.chat.side_effect = [
        LLMResponse(
            content='{"action": "synthesize"}',
            tool_calls=[],
            input_tokens=100,
            output_tokens=50,
            model=f"test-{provider}",
        ),
        LLMResponse(
            content=f"Answer from {provider}",
            tool_calls=[],
            input_tokens=80,
            output_tokens=30,
            model=f"test-{provider}",
        ),
    ]
    mock.get_cost = lambda inp, out: 0.001
    return mock


class TestComparisonRunner:
    async def test_runs_across_multiple_backends(self):
        backends = {
            "claude": _make_mock_llm("claude"),
            "gpt4o": _make_mock_llm("gpt4o"),
        }
        registry = ToolRegistry()
        runner = ComparisonRunner(backends, registry)

        results = await runner.run_comparison("What is 2+2?")

        assert len(results) == 2
        assert results[0].provider == "claude"
        assert results[1].provider == "gpt4o"

    async def test_captures_metrics(self):
        backends = {"claude": _make_mock_llm("claude")}
        registry = ToolRegistry()
        runner = ComparisonRunner(backends, registry)

        results = await runner.run_comparison("test query")

        result = results[0]
        assert result.provider == "claude"
        assert result.final_answer == "Answer from claude"
        assert result.trace is not None
        assert result.trace.status == "completed"
        assert result.trace.llm_provider == "claude"
        assert len(result.trace.spans) > 0

    async def test_single_backend(self):
        backends = {"llama3": _make_mock_llm("llama3")}
        registry = ToolRegistry()
        runner = ComparisonRunner(backends, registry)

        results = await runner.run_comparison("test")

        assert len(results) == 1
        assert results[0].provider == "llama3"
