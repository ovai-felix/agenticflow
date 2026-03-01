"""Report generation: markdown tables, heatmaps, and analysis."""

from __future__ import annotations

from pathlib import Path

from agent_eval.models import EvaluationRun, FailureCategory, ProviderAggregates


class ReportBuilder:
    """Build markdown evaluation reports from EvaluationRun data."""

    @staticmethod
    def build_comparison_table(run: EvaluationRun) -> str:
        """Build a markdown comparison table with provider columns and metric rows."""
        providers = sorted(run.provider_aggregates.keys())
        if not providers:
            return "No provider data available.\n"

        lines = ["## Provider Comparison", ""]
        header = "| Metric | " + " | ".join(providers) + " |"
        sep = "|---|" + "|".join(["---"] * len(providers)) + "|"
        lines.extend([header, sep])

        metrics = [
            ("Completion Rate", lambda a: f"{a.completion_rate:.1%}"),
            ("Avg Task Completion", lambda a: f"{a.avg_task_completion:.2f}"),
            ("Avg Output Quality", lambda a: f"{a.avg_output_quality:.2f}"),
            ("Avg Efficiency", lambda a: f"{a.avg_efficiency:.2f}"),
            ("Avg Tool Accuracy", lambda a: f"{a.avg_tool_accuracy:.2f}"),
            ("Avg Latency (ms)", lambda a: f"{a.avg_latency_ms:.0f}"),
            ("Avg Cost ($)", lambda a: f"${a.avg_cost_usd:.4f}"),
            ("Total Cost ($)", lambda a: f"${a.total_cost_usd:.4f}"),
            ("Total Runs", lambda a: str(a.total_runs)),
        ]

        for name, fmt in metrics:
            values = []
            for p in providers:
                agg = run.provider_aggregates[p]
                values.append(fmt(agg))
            lines.append(f"| {name} | " + " | ".join(values) + " |")

        return "\n".join(lines) + "\n"

    @staticmethod
    def build_failure_heatmap(run: EvaluationRun) -> str:
        """Build a failure_category x provider table."""
        providers = sorted(run.provider_aggregates.keys())
        if not providers:
            return "No failure data available.\n"

        categories = [fc for fc in FailureCategory if fc != FailureCategory.NO_FAILURE]

        lines = ["## Failure Heatmap", ""]
        header = "| Failure Category | " + " | ".join(providers) + " |"
        sep = "|---|" + "|".join(["---"] * len(providers)) + "|"
        lines.extend([header, sep])

        for cat in categories:
            values = []
            for p in providers:
                agg = run.provider_aggregates[p]
                count = agg.failure_breakdown.get(cat, 0)
                values.append(str(count))
            lines.append(f"| {cat.value} | " + " | ".join(values) + " |")

        return "\n".join(lines) + "\n"

    @staticmethod
    def build_per_provider_analysis(
        provider: str, agg: ProviderAggregates
    ) -> str:
        """Build a narrative paragraph for one provider."""
        lines = [f"### {provider}", ""]
        lines.append(
            f"{provider} completed {agg.completion_rate:.0%} of queries "
            f"across {agg.total_runs} runs. "
            f"Average task completion score was {agg.avg_task_completion:.2f}/1.0, "
            f"with output quality averaging {agg.avg_output_quality:.2f}/5.0. "
            f"Tool efficiency was {agg.avg_efficiency:.2f} "
            f"and tool selection accuracy was {agg.avg_tool_accuracy:.2f}. "
            f"Average latency was {agg.avg_latency_ms:.0f}ms "
            f"at an average cost of ${agg.avg_cost_usd:.4f} per query "
            f"(total: ${agg.total_cost_usd:.4f})."
        )

        if agg.failure_breakdown:
            non_zero = {k: v for k, v in agg.failure_breakdown.items() if v > 0 and k != "no_failure"}
            if non_zero:
                lines.append("")
                lines.append("Failures: " + ", ".join(f"{k}={v}" for k, v in non_zero.items()))

        return "\n".join(lines) + "\n"

    @staticmethod
    def build_full_report(run: EvaluationRun) -> str:
        """Build a complete markdown evaluation report."""
        sections = [
            "# Evaluation Report",
            "",
            f"**Eval ID:** {run.eval_id}  ",
            f"**Started:** {run.started_at}  ",
            f"**Completed:** {run.completed_at}  ",
            f"**Queries:** {len(run.queries)}  ",
            f"**Total Results:** {len(run.results)}  ",
            "",
            ReportBuilder.build_comparison_table(run),
            ReportBuilder.build_failure_heatmap(run),
            "## Per-Provider Analysis",
            "",
        ]

        for provider in sorted(run.provider_aggregates.keys()):
            agg = run.provider_aggregates[provider]
            sections.append(ReportBuilder.build_per_provider_analysis(provider, agg))

        return "\n".join(sections)

    @staticmethod
    def save_report(run: EvaluationRun, path: str | Path) -> Path:
        """Write the full report to a file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        content = ReportBuilder.build_full_report(run)
        p.write_text(content)
        return p
