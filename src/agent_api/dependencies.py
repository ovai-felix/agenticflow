"""Dependency injection helpers for FastAPI."""

from __future__ import annotations

from typing import Any

from fastapi import Request

from agent_api.confirmation import APIConfirmationHandler


def get_session_manager(request: Request) -> Any:
    """Retrieve the SessionManager from app.state."""
    return request.app.state.session_manager


def get_trace_store(request: Request) -> Any:
    """Retrieve the TraceStore from app.state."""
    return request.app.state.trace_store


def get_confirmation_handler(request: Request) -> APIConfirmationHandler:
    """Retrieve the APIConfirmationHandler from app.state."""
    return request.app.state.confirmation_handler


def get_comparison_runner(request: Request) -> Any:
    """Retrieve the ComparisonRunner from app.state."""
    return request.app.state.comparison_runner
