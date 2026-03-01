"""Redis-backed session store with TTL and SCAN-based listing."""

from __future__ import annotations

import redis.asyncio as aioredis

from agent_memory.config import MemorySettings
from agent_memory.exceptions import SessionNotFoundError, StoreUnavailableError
from agent_memory.models import SessionRecord


class RedisSessionStore:
    """Low-level CRUD for session records in Redis."""

    def __init__(self, settings: MemorySettings | None = None) -> None:
        self._settings = settings or MemorySettings()
        self._client: aioredis.Redis | None = None

    async def connect(self) -> None:
        """Create connection pool. Call once at startup."""
        try:
            self._client = aioredis.from_url(
                self._settings.redis_url,
                decode_responses=False,
            )
        except Exception as exc:
            raise StoreUnavailableError(f"Cannot connect to Redis: {exc}") from exc

    async def disconnect(self) -> None:
        """Close connection pool."""
        if self._client:
            await self._client.aclose()
            self._client = None

    def _ensure_client(self) -> aioredis.Redis:
        if self._client is None:
            raise StoreUnavailableError("Redis client not connected. Call connect() first.")
        return self._client

    def _key(self, session_id: str) -> str:
        return f"{self._settings.session_key_prefix}:{session_id}"

    async def save(self, record: SessionRecord) -> None:
        """Upsert session. Resets TTL on every write."""
        client = self._ensure_client()
        key = self._key(record.session_id)
        await client.set(key, record.to_redis_bytes(), ex=self._settings.session_ttl_seconds)

    async def load(self, session_id: str) -> SessionRecord:
        """Load session. Raises SessionNotFoundError if missing or expired."""
        client = self._ensure_client()
        key = self._key(session_id)
        data = await client.get(key)
        if data is None:
            raise SessionNotFoundError(f"Session {session_id!r} not found or expired")
        return SessionRecord.from_redis_bytes(data)

    async def delete(self, session_id: str) -> bool:
        """Delete session. Returns True if existed, False if already gone."""
        client = self._ensure_client()
        key = self._key(session_id)
        deleted = await client.delete(key)
        return bool(deleted)

    async def list_sessions(self) -> list[str]:
        """List all session IDs using SCAN (non-blocking)."""
        client = self._ensure_client()
        pattern = f"{self._settings.session_key_prefix}:*"
        prefix_len = len(self._settings.session_key_prefix) + 1
        session_ids: list[str] = []
        async for key in client.scan_iter(match=pattern, count=100):
            key_str = key.decode() if isinstance(key, bytes) else key
            session_ids.append(key_str[prefix_len:])
        return session_ids

    async def touch(self, session_id: str) -> bool:
        """Reset TTL without modifying data. Returns True if key exists."""
        client = self._ensure_client()
        key = self._key(session_id)
        return bool(await client.expire(key, self._settings.session_ttl_seconds))
