"""Configuration for the memory layer via environment variables."""

from __future__ import annotations

from pydantic_settings import BaseSettings


class MemorySettings(BaseSettings):
    """Settings for session persistence and memory management."""

    redis_url: str = "redis://localhost:6379/0"
    session_ttl_seconds: int = 86_400  # 24 hours
    max_turns_before_summary: int = 20
    session_key_prefix: str = "session"

    model_config = {"env_prefix": "AGENT_", "env_file": ".env"}
