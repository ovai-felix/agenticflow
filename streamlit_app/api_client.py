"""HTTP client wrapper for the FastAPI agent endpoints."""

from __future__ import annotations

import os
from typing import Any, Generator

import httpx


class AgentAPIClient:
    """Synchronous wrapper around the agent API endpoints."""

    def __init__(self, base_url: str | None = None) -> None:
        self._base_url = (
            base_url or os.environ.get("AGENT_API_URL", "http://localhost:8000")
        ).rstrip("/")

    def query(
        self,
        query: str,
        llm_provider: str = "claude",
        session_id: str | None = None,
        max_steps: int = 5,
    ) -> dict[str, Any]:
        """POST /agent/query — synchronous query."""
        payload: dict[str, Any] = {
            "query": query,
            "llm_provider": llm_provider,
            "max_steps": max_steps,
        }
        if session_id:
            payload["session_id"] = session_id

        with httpx.Client(timeout=120.0) as client:
            resp = client.post(f"{self._base_url}/agent/query", json=payload)
            resp.raise_for_status()
            return resp.json()

    def chat_stream(
        self,
        query: str,
        llm_provider: str = "claude",
        session_id: str | None = None,
        max_steps: int = 5,
    ) -> Generator[dict[str, Any], None, None]:
        """POST /agent/chat — SSE streaming, yields parsed events."""
        payload: dict[str, Any] = {
            "query": query,
            "llm_provider": llm_provider,
            "max_steps": max_steps,
        }
        if session_id:
            payload["session_id"] = session_id

        with httpx.Client(timeout=120.0) as client:
            with client.stream(
                "POST", f"{self._base_url}/agent/chat", json=payload
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if line.startswith("data:"):
                        import json

                        data = line[len("data:") :].strip()
                        if data:
                            try:
                                yield json.loads(data)
                            except json.JSONDecodeError:
                                pass

    def confirm(self, session_id: str, approved: bool) -> dict[str, Any]:
        """POST /agent/confirm — approve/reject pending confirmation."""
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                f"{self._base_url}/agent/confirm",
                json={"session_id": session_id, "approved": approved},
            )
            resp.raise_for_status()
            return resp.json()

    def get_trace(self, trace_id: str) -> dict[str, Any]:
        """GET /agent/trace/{id} — retrieve trace with Mermaid."""
        with httpx.Client(timeout=30.0) as client:
            resp = client.get(f"{self._base_url}/agent/trace/{trace_id}")
            resp.raise_for_status()
            return resp.json()

    def compare(
        self, query: str, max_steps: int = 5
    ) -> dict[str, Any]:
        """POST /agent/compare — run query across all LLMs."""
        with httpx.Client(timeout=300.0) as client:
            resp = client.post(
                f"{self._base_url}/agent/compare",
                json={"query": query, "max_steps": max_steps},
            )
            resp.raise_for_status()
            return resp.json()

    def health(self) -> bool:
        """GET /health — check API availability."""
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(f"{self._base_url}/health")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False
