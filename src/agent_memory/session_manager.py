"""Session manager: orchestrates load → inject → run graph → save."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

import ulid

from agent_core.llm.base import LLMBackend
from agent_core.state import AgentState
from agent_memory.config import MemorySettings
from agent_memory.memory_manager import MemoryManager
from agent_memory.models import SessionRecord
from agent_memory.redis_store import RedisSessionStore
from agent_tools import ToolRegistry


class SessionManager:
    """High-level orchestrator for multi-turn conversations.

    Usage::

        manager = SessionManager(store, llm, registry)
        session_id = await manager.create_session()
        result = await manager.run_turn(session_id, "What is the capital of France?")
        result2 = await manager.run_turn(session_id, "And what is its population?")
    """

    def __init__(
        self,
        store: RedisSessionStore,
        llm: LLMBackend,
        registry: ToolRegistry,
        settings: MemorySettings | None = None,
        trace_store: Any | None = None,
        cost_threshold: float = 0.50,
    ) -> None:
        self._store = store
        self._llm = llm
        self._registry = registry
        self._settings = settings or MemorySettings()
        self._memory = MemoryManager(settings=self._settings)
        self._graph: Any | None = None
        self._trace_store = trace_store
        self._cost_threshold = cost_threshold

    def _get_graph(self) -> Any:
        """Lazily build and cache the compiled graph."""
        if self._graph is None:
            from langgraph.checkpoint.memory import MemorySaver

            from agent_core.graph import build_graph

            self._graph = build_graph(self._llm, self._registry, checkpointer=MemorySaver())
        return self._graph

    # ── Session lifecycle ─────────────────────────────────────────────────

    async def create_session(
        self,
        llm_provider: str = "claude",
        session_id: str | None = None,
    ) -> str:
        """Create a new blank session and persist it. Returns session_id."""
        sid = session_id or str(ulid.new())
        now = datetime.now(tz=UTC)
        record = SessionRecord(
            session_id=sid,
            created_at=now,
            updated_at=now,
            llm_provider=llm_provider,
        )
        await self._store.save(record)
        return sid

    async def get_session(self, session_id: str) -> SessionRecord:
        """Load and return a session. Raises SessionNotFoundError if missing."""
        return await self._store.load(session_id)

    async def delete_session(self, session_id: str) -> bool:
        """Delete a session. Returns True if it existed."""
        return await self._store.delete(session_id)

    async def list_sessions(self) -> list[str]:
        """Return all active session IDs."""
        return await self._store.list_sessions()

    # ── Turn execution ────────────────────────────────────────────────────

    async def run_turn(
        self,
        session_id: str,
        query: str,
        max_steps: int = 5,
    ) -> dict[str, Any]:
        """Execute one user turn within an existing session.

        1. Load session from Redis.
        2. Summarize if conversation history is long.
        3. Build AgentState with cross-turn context.
        4. Run the LangGraph graph.
        5. Extract results, update session, save.
        6. Return structured result dict.
        """
        record = await self._store.load(session_id)

        # Summarize if needed
        if self._memory.needs_summarization(record):
            record = await self._memory.summarize_and_compress(record, self._llm)

        # Build state with cross-turn context
        state = self._memory.build_initial_state_with_context(
            query=query,
            record=record,
            llm_provider=record.llm_provider,
            max_steps=max_steps,
        )

        # Set up tracing
        trace = None
        trace_token = None
        try:
            from agent_trace.context import clear_current_trace, set_current_trace
            from agent_trace.cost import CostTracker
            from agent_trace.models import TraceRecord

            trace = TraceRecord(
                session_id=session_id,
                query=query,
                llm_provider=record.llm_provider,
            )
            trace_token = set_current_trace(trace)
        except ImportError:
            pass

        # Run graph with unique per-turn thread_id and 90s timeout
        thread_id = f"{session_id}:turn:{len(record.turns)}"
        graph = self._get_graph()
        try:
            completed_state: AgentState = await asyncio.wait_for(
                graph.ainvoke(
                    state,
                    config={"configurable": {"thread_id": thread_id}},
                ),
                timeout=90.0,
            )
        except TimeoutError:
            completed_state = dict(state)  # type: ignore[assignment]
            completed_state["status"] = "done"
            completed_state["final_answer"] = (
                "The query timed out after 90 seconds. "
                "Partial findings: "
                + (state.get("working_memory") or "No results gathered.")
            )
        finally:
            if trace_token is not None:
                clear_current_trace(trace_token)

        # Finalize trace
        cost_warnings: list[str] = []
        trace_id: str | None = None
        if trace is not None:
            trace.finalize()
            try:
                cost_tracker = CostTracker(threshold_usd=self._cost_threshold)
                cost_warnings = cost_tracker.check_alerts(trace)
                trace.cost_warnings = cost_warnings
            except NameError:
                pass
            trace_id = trace.trace_id
            if self._trace_store is not None:
                await self._trace_store.save(trace)

        # Extract results and persist
        updated_record = self._memory.extract_turn_result(record, completed_state, query)
        await self._store.save(updated_record)

        return {
            "session_id": session_id,
            "turn_index": len(updated_record.turns) - 1,
            "final_answer": completed_state.get("final_answer"),
            "status": completed_state.get("status"),
            "working_memory": completed_state.get("working_memory"),
            "structured_data": completed_state.get("structured_data"),
            "total_tokens": completed_state.get("total_tokens"),
            "total_cost": completed_state.get("total_cost"),
            "trace_id": trace_id,
            "cost_warnings": cost_warnings,
        }
