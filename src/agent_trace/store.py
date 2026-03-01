"""TraceStore: persist traces in Redis or local JSON files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent_trace.models import TraceRecord


class TraceStore:
    """Stores traces in Redis with local JSON fallback."""

    def __init__(
        self,
        redis_client: Any | None = None,
        json_dir: Path | None = None,
        key_prefix: str = "trace",
        ttl_seconds: int = 86_400 * 7,
    ) -> None:
        self._redis = redis_client
        self._json_dir = json_dir or Path("traces")
        self._prefix = key_prefix
        self._ttl = ttl_seconds

    def _key(self, trace_id: str) -> str:
        return f"{self._prefix}:{trace_id}"

    async def save(self, trace: TraceRecord) -> None:
        """Persist a trace to Redis or JSON file."""
        if self._redis is not None:
            await self._redis.set(
                self._key(trace.trace_id),
                trace.to_redis_bytes(),
                ex=self._ttl,
            )
        else:
            self._json_dir.mkdir(parents=True, exist_ok=True)
            path = self._json_dir / f"{trace.trace_id}.json"
            path.write_text(trace.model_dump_json(indent=2))

    async def load(self, trace_id: str) -> TraceRecord | None:
        """Load a trace by ID. Returns None if not found."""
        if self._redis is not None:
            data = await self._redis.get(self._key(trace_id))
            if data is None:
                return None
            return TraceRecord.from_redis_bytes(data)
        path = self._json_dir / f"{trace_id}.json"
        if not path.exists():
            return None
        return TraceRecord.model_validate_json(path.read_text())

    async def list_traces(self, limit: int = 50) -> list[str]:
        """List trace IDs."""
        if self._redis is not None:
            pattern = f"{self._prefix}:*"
            ids: list[str] = []
            async for key in self._redis.scan_iter(match=pattern, count=100):
                key_str = key.decode() if isinstance(key, bytes) else key
                ids.append(key_str[len(self._prefix) + 1 :])
                if len(ids) >= limit:
                    break
            return ids
        if not self._json_dir.exists():
            return []
        files = sorted(self._json_dir.glob("*.json"), reverse=True)[:limit]
        return [f.stem for f in files]
