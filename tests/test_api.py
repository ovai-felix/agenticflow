"""Tests for the FastAPI endpoints using httpx AsyncClient + ASGITransport."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from agent_api.confirmation import APIConfirmationHandler
from agent_api.routers import compare, confirm, query, trace
from agent_trace.models import SpanRecord, TraceRecord
from agent_trace.store import TraceStore


# -- Minimal mock session manager for testing --


class MockSessionManager:
    """Minimal mock that tracks created sessions and returns canned results."""

    def __init__(self):
        self._sessions: dict[str, dict] = {}
        self._counter = 0

    async def create_session(self, llm_provider: str = "claude", session_id=None):
        self._counter += 1
        sid = session_id or f"test-session-{self._counter}"
        self._sessions[sid] = {"llm_provider": llm_provider}
        return sid

    async def run_turn(self, session_id: str, query: str, max_steps: int = 5):
        return {
            "final_answer": f"Mock answer for: {query}",
            "status": "done",
            "working_memory": "",
            "structured_data": {},
            "total_tokens": 42,
            "cost_usd": 0.001,
            "trace_id": "mock-trace-id",
            "warnings": [],
        }


class MockComparisonRunner:
    async def run_comparison(self, query_text, max_steps=5):
        from agent_trace.comparison import ComparisonResult

        trace = TraceRecord(query=query_text, llm_provider="mock")
        trace.finalize()
        return [
            ComparisonResult(
                provider="mock",
                trace=trace,
                steps=1,
                total_tokens=50,
                cost_usd=0.002,
                latency_ms=100,
                final_answer="Mock comparison answer",
                tool_calls=["web_search"],
            )
        ]


@pytest.fixture
def test_app(tmp_path):
    """Create a test FastAPI app with mock dependencies."""
    app = FastAPI()
    app.include_router(query.router)
    app.include_router(confirm.router)
    app.include_router(trace.router)
    app.include_router(compare.router)

    app.state.session_manager = MockSessionManager()
    app.state.confirmation_handler = APIConfirmationHandler()
    app.state.trace_store = TraceStore(json_dir=tmp_path / "traces")
    app.state.comparison_runner = MockComparisonRunner()

    return app


@pytest.fixture
async def client(test_app):
    transport = ASGITransport(app=test_app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


class TestQueryEndpoint:
    async def test_query_creates_session(self, client):
        resp = await client.post(
            "/agent/query",
            json={"query": "Hello", "llm_provider": "claude"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["session_id"].startswith("test-session-")
        assert "Mock answer" in data["final_answer"]

    async def test_query_with_existing_session(self, client):
        # First create a session
        resp1 = await client.post(
            "/agent/query",
            json={"query": "First"},
        )
        session_id = resp1.json()["session_id"]

        # Use existing session
        resp2 = await client.post(
            "/agent/query",
            json={"query": "Second", "session_id": session_id},
        )
        assert resp2.status_code == 200
        assert resp2.json()["session_id"] == session_id

    async def test_query_returns_trace_id(self, client):
        resp = await client.post(
            "/agent/query",
            json={"query": "Test"},
        )
        data = resp.json()
        assert data["trace_id"] == "mock-trace-id"


class TestTraceEndpoint:
    async def test_trace_not_found(self, client):
        resp = await client.get("/agent/trace/nonexistent")
        assert resp.status_code == 404

    async def test_trace_returns_mermaid(self, client, test_app):
        # Save a trace first
        trace = TraceRecord(query="test query", llm_provider="claude")
        trace.spans.append(
            SpanRecord(trace_id=trace.trace_id, name="planner", latency_ms=100)
        )
        trace.finalize()
        await test_app.state.trace_store.save(trace)

        resp = await client.get(f"/agent/trace/{trace.trace_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["trace_id"] == trace.trace_id
        assert "graph TD" in data["mermaid"]
        assert data["span_count"] == 1


class TestConfirmEndpoint:
    async def test_confirm_no_pending(self, client):
        resp = await client.post(
            "/agent/confirm",
            json={"session_id": "no-such-session", "approved": True},
        )
        assert resp.status_code == 404

    async def test_confirm_pending_resolves(self, client, test_app):
        import asyncio

        handler = test_app.state.confirmation_handler

        async def _wait_for_confirmation():
            return await handler.request_confirmation(
                "web_search", {}, "Search web", session_id="s1"
            )

        task = asyncio.create_task(_wait_for_confirmation())
        await asyncio.sleep(0.05)  # Let the future be registered

        resp = await client.post(
            "/agent/confirm",
            json={"session_id": "s1", "approved": True},
        )
        assert resp.status_code == 200
        assert resp.json()["message"] == "Tool execution approved"

        result = await task
        assert result is True


class TestCompareEndpoint:
    async def test_compare_returns_results(self, client):
        resp = await client.post(
            "/agent/compare",
            json={"query": "Test comparison"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["query"] == "Test comparison"
        assert len(data["results"]) == 1
        assert data["results"][0]["provider"] == "mock"
