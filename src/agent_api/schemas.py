"""Pydantic request/response models for the FastAPI endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """POST /agent/query request body."""

    query: str
    llm_provider: str = "claude"
    session_id: str | None = None
    max_steps: int = 5


class QueryResponse(BaseModel):
    """POST /agent/query response body."""

    session_id: str
    final_answer: str = ""
    status: str = "done"
    working_memory: str = ""
    structured_data: dict[str, Any] = Field(default_factory=dict)
    total_tokens: int = 0
    cost_usd: float = 0.0
    trace_id: str = ""
    warnings: list[str] = Field(default_factory=list)


class ChatRequest(BaseModel):
    """POST /agent/chat request body."""

    query: str
    llm_provider: str = "claude"
    session_id: str | None = None
    max_steps: int = 5


class ConfirmRequest(BaseModel):
    """POST /agent/confirm request body."""

    session_id: str
    approved: bool


class ConfirmResponse(BaseModel):
    """POST /agent/confirm response body."""

    status: str = "ok"
    message: str = ""


class TraceResponse(BaseModel):
    """GET /agent/trace/{id} response body."""

    trace_id: str
    query: str = ""
    llm_provider: str = ""
    status: str = ""
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    span_count: int = 0
    mermaid: str = ""


class CompareRequest(BaseModel):
    """POST /agent/compare request body."""

    query: str
    max_steps: int = 5


class CompareProviderResult(BaseModel):
    """Per-provider result within a CompareResponse."""

    provider: str
    final_answer: str = ""
    steps: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    tool_calls: list[str] = Field(default_factory=list)
    trace_id: str = ""


class CompareResponse(BaseModel):
    """POST /agent/compare response body."""

    query: str
    results: list[CompareProviderResult] = Field(default_factory=list)


class WSMessage(BaseModel):
    """WebSocket inbound message format."""

    action: str = "query"
    query: str = ""
    session_id: str | None = None
    llm_provider: str = "claude"
    max_steps: int = 5
    approved: bool | None = None
