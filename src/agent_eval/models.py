"""Evaluation data models for benchmarking LLM backends."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class QueryCategory(StrEnum):
    SIMPLE = "simple"
    MEDIUM = "medium"
    COMPLEX = "complex"
    CLARIFICATION = "clarification"
    WRITE_OP = "write_op"


class FailureCategory(StrEnum):
    WRONG_TOOL = "wrong_tool"
    WRONG_ARGS = "wrong_args"
    HALLUCINATION = "hallucination"
    CYCLE = "cycle"
    MALFORMED_CALL = "malformed_call"
    MISSED_CLARIFICATION = "missed_clarification"
    TIMEOUT = "timeout"
    NO_FAILURE = "no_failure"


class BenchmarkQuery(BaseModel):
    """A single benchmark query with expected outcomes."""

    query_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    query: str
    category: QueryCategory
    source: str = "custom"
    min_steps: int = 1
    expected_tools: list[str] = Field(default_factory=list)
    ground_truth_answer: str = ""


class SingleRunResult(BaseModel):
    """Metrics from a single query execution on one LLM backend."""

    query_id: str = ""
    provider: str = ""
    run_index: int = 0
    steps: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    final_answer: str = ""
    tool_calls: list[str] = Field(default_factory=list)
    failure_categories: list[FailureCategory] = Field(default_factory=list)
    task_completion_score: float = 0.0
    task_completion_reasoning: str = ""
    output_quality_score: float = 0.0
    output_quality_reasoning: str = ""
    trace_id: str = ""


class ProviderAggregates(BaseModel):
    """Aggregated metrics for a single LLM provider across all queries."""

    provider: str = ""
    total_runs: int = 0
    completion_rate: float = 0.0
    avg_task_completion: float = 0.0
    avg_output_quality: float = 0.0
    avg_efficiency: float = 0.0
    avg_tool_accuracy: float = 0.0
    avg_latency_ms: float = 0.0
    avg_cost_usd: float = 0.0
    total_cost_usd: float = 0.0
    failure_breakdown: dict[str, int] = Field(default_factory=dict)
    by_category: dict[str, dict[str, float]] = Field(default_factory=dict)


class EvaluationRun(BaseModel):
    """Top-level container for a complete evaluation run."""

    eval_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    started_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))
    completed_at: datetime | None = None
    queries: list[BenchmarkQuery] = Field(default_factory=list)
    results: list[SingleRunResult] = Field(default_factory=list)
    provider_aggregates: dict[str, ProviderAggregates] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def finalize(self) -> None:
        """Mark the evaluation run as completed."""
        self.completed_at = datetime.now(tz=UTC)
