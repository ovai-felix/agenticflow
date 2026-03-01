"""Safety controls: deduplication, cycle detection, budget enforcement."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def make_cache_key(tool_name: str, args: dict[str, Any]) -> str:
    """Deterministic key for tool+args deduplication."""
    serialized = json.dumps({"tool": tool_name, "args": args}, sort_keys=True)
    return hashlib.sha256(serialized.encode()).hexdigest()


def check_tool_dedup(
    cache: dict[str, Any], tool_name: str, args: dict[str, Any]
) -> dict[str, Any] | None:
    """Return cached result dict if this exact call was made before, else None."""
    key = make_cache_key(tool_name, args)
    return cache.get(key)


def store_tool_result(
    cache: dict[str, Any],
    tool_name: str,
    args: dict[str, Any],
    result: dict[str, Any],
) -> None:
    """Store a tool result in the dedup cache."""
    key = make_cache_key(tool_name, args)
    cache[key] = result


def detect_cycle(current_plan: str, previous_plan: str | None) -> bool:
    """Return True if the agent proposed the same plan twice in a row."""
    if previous_plan is None:
        return False
    return current_plan.strip() == previous_plan.strip()


def should_force_synthesis(
    step_count: int,
    max_steps: int,
    total_tokens: int,
    token_budget: int = 50_000,
) -> bool:
    """Check if any budget/safety condition requires forced synthesis."""
    if step_count >= max_steps:
        return True
    if total_tokens > token_budget:
        return True
    return False
