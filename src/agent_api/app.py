"""FastAPI application factory with lifespan management."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: set up dependencies, tear down on shutdown."""
    from agent_api.confirmation import APIConfirmationHandler
    from agent_tools import AutoApproveHandler, ToolLogger, ToolRegistry
    from agent_tools.tools.web_search import WebSearchTool
    from agent_trace.comparison import ComparisonRunner
    from agent_trace.store import TraceStore

    # Redis connection (graceful fallback)
    redis_client = None
    redis_url = os.environ.get("AGENT_REDIS_URL", "redis://localhost:6379/0")
    try:
        import redis.asyncio as aioredis

        redis_client = aioredis.from_url(redis_url)
        await redis_client.ping()
        logger.info("Connected to Redis at %s", redis_url)
    except Exception as exc:
        logger.warning("Redis unavailable (%s), using JSON-only traces: %s", redis_url, exc)
        redis_client = None

    # Trace store
    trace_store = TraceStore(
        redis_client=redis_client,
        json_dir=Path("traces"),
    )

    # Confirmation handler
    cost_threshold = float(os.environ.get("AGENT_COST_THRESHOLD_USD", "0.50"))
    confirmation_handler = APIConfirmationHandler(timeout=120.0)

    # Tool registry
    tool_logger = ToolLogger()
    registry = ToolRegistry(
        confirmation_handler=AutoApproveHandler(),
        tool_logger=tool_logger,
    )

    # Register available tools
    tavily_key = os.environ.get("TAVILY_API_KEY", "")
    if tavily_key:
        registry.register(WebSearchTool(api_key=tavily_key))

    # LLM backend
    llm_provider = os.environ.get("LLM_PROVIDER", "claude")
    try:
        from agent_core.llm import create_llm_backend

        llm = create_llm_backend(llm_provider)
    except Exception as exc:
        logger.warning("Failed to create LLM backend '%s': %s", llm_provider, exc)
        llm = None

    # Session manager
    session_manager = None
    if llm is not None:
        try:
            from agent_memory.config import MemorySettings
            from agent_memory.redis_store import RedisSessionStore
            from agent_memory.session_manager import SessionManager

            settings = MemorySettings()
            store = RedisSessionStore(settings=settings)
            if redis_client is not None:
                store._client = redis_client
            else:
                await store.connect()

            session_manager = SessionManager(
                store=store,
                llm=llm,
                registry=registry,
                settings=settings,
                trace_store=trace_store,
                cost_threshold=cost_threshold,
            )
        except Exception as exc:
            logger.warning("Failed to create SessionManager: %s", exc)

    # Comparison runner
    backends = {}
    if llm is not None:
        backends[llm_provider] = llm
    comparison_runner = ComparisonRunner(backends=backends, registry=registry)

    # Store on app.state
    app.state.redis_client = redis_client
    app.state.trace_store = trace_store
    app.state.confirmation_handler = confirmation_handler
    app.state.session_manager = session_manager
    app.state.comparison_runner = comparison_runner
    app.state.registry = registry

    yield

    # Shutdown
    if redis_client is not None:
        await redis_client.aclose()
        logger.info("Redis connection closed")


def create_app() -> FastAPI:
    """Create the FastAPI application with all routers."""
    app = FastAPI(
        title="Agentic Workflow API",
        version="0.4.0",
        lifespan=lifespan,
    )

    from agent_api.routers import chat, compare, confirm, query, trace, ws

    app.include_router(query.router)
    app.include_router(chat.router)
    app.include_router(confirm.router)
    app.include_router(trace.router)
    app.include_router(compare.router)
    app.include_router(ws.router)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    return app


app = create_app()
