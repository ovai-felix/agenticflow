"""Tests for agent_trace.context — contextvars propagation."""

from __future__ import annotations

import asyncio

from agent_trace.context import clear_current_trace, get_current_trace, set_current_trace
from agent_trace.models import TraceRecord


class TestTraceContext:
    def test_default_is_none(self):
        assert get_current_trace() is None

    def test_set_and_get(self):
        trace = TraceRecord(query="test")
        token = set_current_trace(trace)
        try:
            assert get_current_trace() is trace
        finally:
            clear_current_trace(token)

    def test_clear_restores_none(self):
        trace = TraceRecord(query="test")
        token = set_current_trace(trace)
        clear_current_trace(token)
        assert get_current_trace() is None

    async def test_isolation_across_tasks(self):
        """Each async task gets its own context."""
        results = {}

        async def task_fn(name: str):
            trace = TraceRecord(query=name)
            token = set_current_trace(trace)
            await asyncio.sleep(0.01)
            current = get_current_trace()
            results[name] = current.query if current else None
            clear_current_trace(token)

        await asyncio.gather(task_fn("task1"), task_fn("task2"))

        assert results["task1"] == "task1"
        assert results["task2"] == "task2"

    async def test_no_leak_after_clear(self):
        trace = TraceRecord(query="test")
        token = set_current_trace(trace)
        clear_current_trace(token)

        async def check():
            return get_current_trace()

        result = await check()
        assert result is None
