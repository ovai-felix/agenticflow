"""Tests for evaluation harness orchestration."""

from __future__ import annotations

from agent_eval.harness import EvaluationHarness
from agent_eval.judge import LLMJudge
from agent_eval.models import BenchmarkQuery, QueryCategory
from agent_trace.comparison import ComparisonResult, ComparisonRunner
from agent_trace.models import SpanKind, SpanRecord, TraceRecord


class MockComparisonRunner:
    """Mock ComparisonRunner that returns predefined results."""

    def __init__(self, providers: list[str]) -> None:
        self._providers = providers

    async def run_comparison(
        self, query: str, max_steps: int = 5
    ) -> list[ComparisonResult]:
        results = []
        for provider in self._providers:
            trace = TraceRecord(query=query, llm_provider=provider)
            trace.spans.append(
                SpanRecord(
                    kind=SpanKind.TOOL_CALL,
                    name="web_search",
                    success=True,
                    trace_id=trace.trace_id,
                )
            )
            trace.finalize()
            results.append(
                ComparisonResult(
                    provider=provider,
                    trace=trace,
                    steps=2,
                    total_tokens=100,
                    cost_usd=0.01,
                    latency_ms=500,
                    final_answer=f"Answer from {provider}",
                    tool_calls=["web_search"],
                )
            )
        return results


class TestEvaluationHarness:
    async def test_runs_all_queries(self):
        runner = MockComparisonRunner(["claude", "gpt4o"])
        harness = EvaluationHarness(
            comparison_runner=runner,
            judge=LLMJudge(),
            runs_per_query=1,
        )
        queries = [
            BenchmarkQuery(
                query_id="q1",
                query="Test query 1",
                category=QueryCategory.SIMPLE,
                expected_tools=["web_search"],
            ),
            BenchmarkQuery(
                query_id="q2",
                query="Test query 2",
                category=QueryCategory.MEDIUM,
                expected_tools=["web_search"],
            ),
        ]
        run = await harness.run_full_evaluation(queries, max_steps=3)

        # 2 queries * 1 run * 2 providers = 4 results
        assert len(run.results) == 4
        assert len(run.queries) == 2
        assert run.completed_at is not None

    async def test_provider_aggregates_populated(self):
        runner = MockComparisonRunner(["claude"])
        harness = EvaluationHarness(
            comparison_runner=runner,
            judge=LLMJudge(),
            runs_per_query=2,
        )
        queries = [
            BenchmarkQuery(
                query_id="q1",
                query="Test query",
                category=QueryCategory.SIMPLE,
                expected_tools=["web_search"],
            ),
        ]
        run = await harness.run_full_evaluation(queries)

        assert "claude" in run.provider_aggregates
        agg = run.provider_aggregates["claude"]
        assert agg.total_runs == 2
        assert agg.provider == "claude"

    async def test_multiple_runs_per_query(self):
        runner = MockComparisonRunner(["claude"])
        harness = EvaluationHarness(
            comparison_runner=runner,
            judge=LLMJudge(),
            runs_per_query=3,
        )
        queries = [
            BenchmarkQuery(
                query_id="q1",
                query="Test",
                category=QueryCategory.SIMPLE,
                expected_tools=["web_search"],
            ),
        ]
        run = await harness.run_full_evaluation(queries)

        # 1 query * 3 runs * 1 provider = 3 results
        assert len(run.results) == 3

    async def test_trace_store_receives_traces(self):
        saved_traces = []

        class MockTraceStore:
            async def save(self, trace):
                saved_traces.append(trace)

        runner = MockComparisonRunner(["claude"])
        harness = EvaluationHarness(
            comparison_runner=runner,
            judge=LLMJudge(),
            trace_store=MockTraceStore(),
            runs_per_query=1,
        )
        queries = [
            BenchmarkQuery(
                query_id="q1",
                query="Test",
                category=QueryCategory.SIMPLE,
                expected_tools=["web_search"],
            ),
        ]
        await harness.run_full_evaluation(queries)

        assert len(saved_traces) == 1

    async def test_empty_queries_returns_empty_run(self):
        runner = MockComparisonRunner(["claude"])
        harness = EvaluationHarness(comparison_runner=runner, runs_per_query=1)
        run = await harness.run_full_evaluation([])

        assert len(run.results) == 0
        assert len(run.provider_aggregates) == 0
