"""Metrics calculation for evaluation runs."""

from __future__ import annotations

from agent_eval.models import (
    BenchmarkQuery,
    FailureCategory,
    ProviderAggregates,
    SingleRunResult,
)


class MetricsCalculator:
    """Calculate tool efficiency, selection accuracy, and aggregations."""

    @staticmethod
    def tool_efficiency(result: SingleRunResult, query: BenchmarkQuery) -> float:
        """Calculate tool efficiency as min_steps / steps_used.

        Returns 1.0 for perfect efficiency, lower for more steps than needed.
        Returns 0.0 if no steps were taken.
        """
        if result.steps == 0:
            return 0.0
        return min(query.min_steps / result.steps, 1.0)

    @staticmethod
    def tool_selection_accuracy(result: SingleRunResult, query: BenchmarkQuery) -> float:
        """Calculate fraction of expected tools that were actually called.

        Returns 1.0 if all expected tools were called.
        Returns 0.0 if no expected tools exist (clarification queries).
        """
        if not query.expected_tools:
            return 0.0
        expected_set = set(query.expected_tools)
        actual_set = set(result.tool_calls)
        matched = expected_set & actual_set
        return len(matched) / len(expected_set)

    @staticmethod
    def aggregate_provider(
        results: list[SingleRunResult],
        queries: list[BenchmarkQuery],
        provider: str,
    ) -> ProviderAggregates:
        """Aggregate metrics for a single provider across all queries."""
        provider_results = [r for r in results if r.provider == provider]
        if not provider_results:
            return ProviderAggregates(provider=provider)

        query_map = {q.query_id: q for q in queries}
        total = len(provider_results)

        # Completion rate: fraction with non-empty, non-timeout answers
        completed = sum(
            1
            for r in provider_results
            if r.final_answer and "timed out" not in r.final_answer.lower()
        )
        completion_rate = completed / total if total > 0 else 0.0

        # Average scores
        avg_task = (
            sum(r.task_completion_score for r in provider_results) / total
            if total > 0
            else 0.0
        )
        avg_quality = (
            sum(r.output_quality_score for r in provider_results) / total
            if total > 0
            else 0.0
        )

        # Average efficiency and tool accuracy
        efficiencies = []
        accuracies = []
        for r in provider_results:
            q = query_map.get(r.query_id)
            if q:
                efficiencies.append(MetricsCalculator.tool_efficiency(r, q))
                accuracies.append(MetricsCalculator.tool_selection_accuracy(r, q))
        avg_efficiency = sum(efficiencies) / len(efficiencies) if efficiencies else 0.0
        avg_accuracy = sum(accuracies) / len(accuracies) if accuracies else 0.0

        # Latency and cost
        avg_latency = sum(r.latency_ms for r in provider_results) / total if total > 0 else 0.0
        avg_cost = sum(r.cost_usd for r in provider_results) / total if total > 0 else 0.0
        total_cost = sum(r.cost_usd for r in provider_results)

        # Failure breakdown
        failure_breakdown: dict[str, int] = {}
        for r in provider_results:
            for fc in r.failure_categories:
                failure_breakdown[fc] = failure_breakdown.get(fc, 0) + 1

        # By category breakdown
        by_category: dict[str, dict[str, float]] = {}
        for r in provider_results:
            q = query_map.get(r.query_id)
            if q:
                cat = q.category
                if cat not in by_category:
                    by_category[cat] = {"count": 0, "total_completion": 0.0}
                by_category[cat]["count"] += 1
                by_category[cat]["total_completion"] += r.task_completion_score
        for cat, data in by_category.items():
            count = data["count"]
            if count > 0:
                data["avg_completion"] = data["total_completion"] / count

        return ProviderAggregates(
            provider=provider,
            total_runs=total,
            completion_rate=completion_rate,
            avg_task_completion=avg_task,
            avg_output_quality=avg_quality,
            avg_efficiency=avg_efficiency,
            avg_tool_accuracy=avg_accuracy,
            avg_latency_ms=avg_latency,
            avg_cost_usd=avg_cost,
            total_cost_usd=total_cost,
            failure_breakdown=failure_breakdown,
            by_category=by_category,
        )
