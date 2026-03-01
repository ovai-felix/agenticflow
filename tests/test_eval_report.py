"""Tests for evaluation report generation."""

from __future__ import annotations

from agent_eval.models import (
    BenchmarkQuery,
    EvaluationRun,
    FailureCategory,
    ProviderAggregates,
    QueryCategory,
    SingleRunResult,
)
from agent_eval.report import ReportBuilder


def _make_run():
    run = EvaluationRun(
        queries=[
            BenchmarkQuery(query_id="q1", query="Test", category=QueryCategory.SIMPLE),
        ],
        results=[
            SingleRunResult(
                query_id="q1",
                provider="claude",
                final_answer="answer",
                failure_categories=[FailureCategory.NO_FAILURE],
            ),
            SingleRunResult(
                query_id="q1",
                provider="gpt4o",
                final_answer="answer",
                failure_categories=[FailureCategory.WRONG_TOOL],
            ),
        ],
        provider_aggregates={
            "claude": ProviderAggregates(
                provider="claude",
                total_runs=1,
                completion_rate=1.0,
                avg_task_completion=0.8,
                avg_output_quality=4.0,
                avg_efficiency=0.9,
                avg_tool_accuracy=1.0,
                avg_latency_ms=500,
                avg_cost_usd=0.01,
                total_cost_usd=0.01,
                failure_breakdown={FailureCategory.NO_FAILURE: 1},
            ),
            "gpt4o": ProviderAggregates(
                provider="gpt4o",
                total_runs=1,
                completion_rate=1.0,
                avg_task_completion=0.6,
                avg_output_quality=3.0,
                avg_efficiency=0.7,
                avg_tool_accuracy=0.5,
                avg_latency_ms=800,
                avg_cost_usd=0.02,
                total_cost_usd=0.02,
                failure_breakdown={FailureCategory.WRONG_TOOL: 1},
            ),
        },
    )
    run.finalize()
    return run


class TestReportBuilder:
    def test_comparison_table_has_providers(self):
        run = _make_run()
        table = ReportBuilder.build_comparison_table(run)
        assert "claude" in table
        assert "gpt4o" in table
        assert "Completion Rate" in table

    def test_comparison_table_has_all_metrics(self):
        run = _make_run()
        table = ReportBuilder.build_comparison_table(run)
        assert "Avg Task Completion" in table
        assert "Avg Output Quality" in table
        assert "Avg Efficiency" in table
        assert "Total Runs" in table

    def test_failure_heatmap_has_categories(self):
        run = _make_run()
        heatmap = ReportBuilder.build_failure_heatmap(run)
        assert "wrong_tool" in heatmap
        assert "timeout" in heatmap
        assert "claude" in heatmap
        assert "gpt4o" in heatmap

    def test_per_provider_analysis(self):
        run = _make_run()
        analysis = ReportBuilder.build_per_provider_analysis(
            "claude", run.provider_aggregates["claude"]
        )
        assert "claude" in analysis
        assert "100%" in analysis
        assert "0.80" in analysis

    def test_full_report_has_sections(self):
        run = _make_run()
        report = ReportBuilder.build_full_report(run)
        assert "# Evaluation Report" in report
        assert "## Provider Comparison" in report
        assert "## Failure Heatmap" in report
        assert "## Per-Provider Analysis" in report
        assert "claude" in report
        assert "gpt4o" in report

    def test_full_report_has_metadata(self):
        run = _make_run()
        report = ReportBuilder.build_full_report(run)
        assert run.eval_id in report
        assert "Queries:" in report

    def test_save_report(self, tmp_path):
        run = _make_run()
        path = ReportBuilder.save_report(run, tmp_path / "report.md")
        assert path.exists()
        content = path.read_text()
        assert "# Evaluation Report" in content

    def test_empty_run_report(self):
        run = EvaluationRun()
        run.finalize()
        table = ReportBuilder.build_comparison_table(run)
        assert "No provider data" in table

    def test_failure_analysis_with_non_zero(self):
        run = _make_run()
        analysis = ReportBuilder.build_per_provider_analysis(
            "gpt4o", run.provider_aggregates["gpt4o"]
        )
        assert "wrong_tool" in analysis
