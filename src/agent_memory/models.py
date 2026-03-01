"""Pydantic models for session persistence."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from agent_core.state import Message


class TurnRecord(BaseModel):
    """A single completed turn within a session."""

    turn_index: int
    query: str
    final_answer: str | None = None
    working_memory_snapshot: str = ""
    structured_data_snapshot: dict[str, Any] = Field(default_factory=dict)
    token_usage: int = 0
    cost: float = 0.0
    completed_at: datetime


class SessionRecord(BaseModel):
    """Full persisted session state."""

    session_id: str
    created_at: datetime
    updated_at: datetime
    llm_provider: str = "claude"

    # Turn history
    turns: list[TurnRecord] = Field(default_factory=list)

    # Cross-turn carry-forward fields
    accumulated_working_memory: str = ""
    accumulated_structured_data: dict[str, Any] = Field(default_factory=dict)

    # Summarized history (populated once turn count exceeds threshold)
    conversation_summary: str = ""

    # Full message history across all turns
    messages: list[Message] = Field(default_factory=list)

    def to_redis_bytes(self) -> bytes:
        """Serialize to bytes for Redis storage."""
        return self.model_dump_json().encode()

    @classmethod
    def from_redis_bytes(cls, data: bytes) -> SessionRecord:
        """Deserialize from Redis bytes."""
        return cls.model_validate_json(data)
