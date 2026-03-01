"""EvaluationHarness: orchestrates N runs per LLM via ComparisonRunner."""

from __future__ import annotations

from typing import Any

from agent_eval.failure import FailureAnalyzer
from agent_eval.judge import LLMJudge
from agent_eval.metrics import MetricsCalculator
from agent_eval.models import BenchmarkQuery, EvaluationRun, SingleRunResult
from agent_trace.comparison import ComparisonRunner
from agent_trace.store import TraceStore


class EvaluationHarness:
    """Run a full evaluation: multiple queries across all LLM backends."""

    def __init__(
        self,
        comparison_runner: ComparisonRunner,
        judge: LLMJudge | None = None,
        trace_store: TraceStore | None = None,
        runs_per_query: int = 3,
    ) -> None:
        self._runner = comparison_runner
        self._judge = judge or LLMJudge()
        self._trace_store = trace_store
        self._runs_per_query = runs_per_query

    async def run_full_evaluation(
        self,
        queries: list[BenchmarkQuery],
        max_steps: int = 5,
    ) -> EvaluationRun:
        """Execute all queries across all providers, score, and aggregate."""
        evaluation = EvaluationRun(queries=queries)
        all_results: list[SingleRunResult] = []
        providers_seen: set[str] = set()

        for query in queries:
            for run_idx in range(self._runs_per_query):
                comparison_results = await self._runner.run_comparison(
                    query.query, max_steps=max_steps
                )

                for cr in comparison_results:
                    providers_seen.add(cr.provider)

                    # Save trace if store available
                    if self._trace_store is not None:
                        await self._trace_store.save(cr.trace)

                    # Score with judge
                    completion_score, completion_reasoning = (
                        await self._judge.score_task_completion(
                            query.query, cr.final_answer
                        )
                    )
                    quality_score, quality_reasoning = (
                        await self._judge.score_output_quality(
                            query.query, cr.final_answer
                        )
                    )

                    result = SingleRunResult(
                        query_id=query.query_id,
                        provider=cr.provider,
                        run_index=run_idx,
                        steps=cr.steps,
                        total_tokens=cr.total_tokens,
                        cost_usd=cr.cost_usd,
                        latency_ms=cr.latency_ms,
                        final_answer=cr.final_answer,
                        tool_calls=cr.tool_calls,
                        task_completion_score=completion_score,
                        task_completion_reasoning=completion_reasoning,
                        output_quality_score=quality_score,
                        output_quality_reasoning=quality_reasoning,
                        trace_id=cr.trace.trace_id,
                    )

                    # Analyze failures
                    result.failure_categories = FailureAnalyzer.analyze(
                        result, query, cr.trace
                    )

                    all_results.append(result)

        evaluation.results = all_results

        # Aggregate per provider
        for provider in providers_seen:
            evaluation.provider_aggregates[provider] = (
                MetricsCalculator.aggregate_provider(all_results, queries, provider)
            )

        evaluation.finalize()
        return evaluation
