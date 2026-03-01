"""Tests for agent_trace.store — TraceStore with JSON and Redis backends."""

from __future__ import annotations

from pathlib import Path

import fakeredis.aioredis

from agent_trace.models import SpanRecord, TraceRecord
from agent_trace.store import TraceStore


class TestJsonStore:
    async def test_save_and_load(self, tmp_path: Path):
        store = TraceStore(json_dir=tmp_path)
        trace = TraceRecord(query="test", session_id="s1")
        trace.spans.append(SpanRecord(trace_id=trace.trace_id, name="planner"))
        trace.finalize()

        await store.save(trace)
        loaded = await store.load(trace.trace_id)

        assert loaded is not None
        assert loaded.trace_id == trace.trace_id
        assert loaded.query == "test"
        assert len(loaded.spans) == 1

    async def test_load_missing_returns_none(self, tmp_path: Path):
        store = TraceStore(json_dir=tmp_path)
        result = await store.load("nonexistent")
        assert result is None

    async def test_list_traces(self, tmp_path: Path):
        store = TraceStore(json_dir=tmp_path)
        t1 = TraceRecord(query="q1")
        t2 = TraceRecord(query="q2")
        await store.save(t1)
        await store.save(t2)

        ids = await store.list_traces()
        assert len(ids) == 2
        assert t1.trace_id in ids
        assert t2.trace_id in ids

    async def test_list_empty_dir(self, tmp_path: Path):
        store = TraceStore(json_dir=tmp_path / "empty")
        ids = await store.list_traces()
        assert ids == []

    async def test_list_with_limit(self, tmp_path: Path):
        store = TraceStore(json_dir=tmp_path)
        for i in range(5):
            await store.save(TraceRecord(query=f"q{i}"))

        ids = await store.list_traces(limit=3)
        assert len(ids) == 3


class TestRedisStore:
    async def test_save_and_load(self):
        redis = fakeredis.aioredis.FakeRedis()
        store = TraceStore(redis_client=redis)
        trace = TraceRecord(query="redis test")
        trace.finalize()

        await store.save(trace)
        loaded = await store.load(trace.trace_id)

        assert loaded is not None
        assert loaded.trace_id == trace.trace_id
        assert loaded.query == "redis test"
        await redis.aclose()

    async def test_load_missing_returns_none(self):
        redis = fakeredis.aioredis.FakeRedis()
        store = TraceStore(redis_client=redis)
        result = await store.load("nonexistent")
        assert result is None
        await redis.aclose()

    async def test_list_traces(self):
        redis = fakeredis.aioredis.FakeRedis()
        store = TraceStore(redis_client=redis)
        t1 = TraceRecord(query="q1")
        t2 = TraceRecord(query="q2")
        await store.save(t1)
        await store.save(t2)

        ids = await store.list_traces()
        assert len(ids) == 2
        await redis.aclose()
