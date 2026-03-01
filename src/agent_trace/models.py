"""Trace data models: SpanRecord and TraceRecord."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class SpanKind(StrEnum):
    NODE = "node"
    TOOL_CALL = "tool_call"
    LLM_CALL = "llm_call"


class SpanRecord(BaseModel):
    """A single span within a trace (node execution, tool call, or LLM call)."""

    span_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    trace_id: str = ""
    parent_span_id: str | None = None
    kind: SpanKind = SpanKind.NODE
    name: str = ""
    node: str = ""
    llm_provider: str = ""
    input_summary: str = ""
    output: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    success: bool = True
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))


class TraceRecord(BaseModel):
    """A complete trace for one query/turn execution."""

    trace_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    session_id: str = ""
    query: str = ""
    llm_provider: str = ""
    spans: list[SpanRecord] = Field(default_factory=list)
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    started_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))
    completed_at: datetime | None = None
    status: str = "running"
    cost_warnings: list[str] = Field(default_factory=list)

    def finalize(self) -> None:
        """Compute aggregates from spans and mark as completed."""
        self.total_tokens_in = sum(s.tokens_in for s in self.spans)
        self.total_tokens_out = sum(s.tokens_out for s in self.spans)
        self.total_cost_usd = sum(s.cost_usd for s in self.spans)
        self.total_latency_ms = sum(s.latency_ms for s in self.spans)
        self.completed_at = datetime.now(tz=UTC)
        self.status = "completed"

    def to_redis_bytes(self) -> bytes:
        """Serialize to bytes for Redis storage."""
        return self.model_dump_json().encode()

    @classmethod
    def from_redis_bytes(cls, data: bytes) -> TraceRecord:
        """Deserialize from Redis bytes."""
        return cls.model_validate_json(data)
