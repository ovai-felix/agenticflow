"""Tests for agent_memory/redis_store.py — CRUD with fakeredis."""

from __future__ import annotations

from datetime import UTC, datetime

import fakeredis.aioredis
import pytest

from agent_memory.config import MemorySettings
from agent_memory.exceptions import SessionNotFoundError, StoreUnavailableError
from agent_memory.models import SessionRecord
from agent_memory.redis_store import RedisSessionStore


@pytest.fixture
async def store():
    """Create a RedisSessionStore backed by fakeredis."""
    settings = MemorySettings(session_ttl_seconds=3600)
    s = RedisSessionStore(settings=settings)
    # Inject fakeredis client directly
    s._client = fakeredis.aioredis.FakeRedis()
    return s


def _make_record(session_id: str = "sess-1") -> SessionRecord:
    now = datetime.now(tz=UTC)
    return SessionRecord(
        session_id=session_id,
        created_at=now,
        updated_at=now,
        llm_provider="claude",
    )


class TestRedisSessionStore:
    async def test_save_and_load(self, store):
        record = _make_record()
        await store.save(record)

        loaded = await store.load("sess-1")
        assert loaded.session_id == "sess-1"
        assert loaded.llm_provider == "claude"

    async def test_load_missing_raises(self, store):
        with pytest.raises(SessionNotFoundError):
            await store.load("nonexistent")

    async def test_delete_existing(self, store):
        await store.save(_make_record())
        assert await store.delete("sess-1") is True

        with pytest.raises(SessionNotFoundError):
            await store.load("sess-1")

    async def test_delete_missing(self, store):
        assert await store.delete("nonexistent") is False

    async def test_list_sessions(self, store):
        await store.save(_make_record("sess-a"))
        await store.save(_make_record("sess-b"))
        await store.save(_make_record("sess-c"))

        ids = await store.list_sessions()
        assert sorted(ids) == ["sess-a", "sess-b", "sess-c"]

    async def test_list_sessions_empty(self, store):
        ids = await store.list_sessions()
        assert ids == []

    async def test_touch_existing(self, store):
        await store.save(_make_record())
        assert await store.touch("sess-1") is True

    async def test_touch_missing(self, store):
        assert await store.touch("nonexistent") is False

    async def test_ttl_is_set(self, store):
        await store.save(_make_record())
        ttl = await store._client.ttl("session:sess-1")
        assert 0 < ttl <= 3600

    async def test_save_overwrites(self, store):
        record = _make_record()
        await store.save(record)

        updated = record.model_copy(
            update={"accumulated_working_memory": "updated"}
        )
        await store.save(updated)

        loaded = await store.load("sess-1")
        assert loaded.accumulated_working_memory == "updated"

    def test_ensure_client_raises_when_not_connected(self):
        s = RedisSessionStore()
        with pytest.raises(StoreUnavailableError):
            s._ensure_client()
