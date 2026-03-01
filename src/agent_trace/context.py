"""Trace context propagation via contextvars."""

from __future__ import annotations

import contextvars

from agent_trace.models import TraceRecord

_current_trace: contextvars.ContextVar[TraceRecord | None] = contextvars.ContextVar(
    "_current_trace", default=None
)


def get_current_trace() -> TraceRecord | None:
    """Return the active trace for the current async task, or None."""
    return _current_trace.get()


def set_current_trace(trace: TraceRecord) -> contextvars.Token:
    """Set the active trace. Returns a token for later reset."""
    return _current_trace.set(trace)


def clear_current_trace(token: contextvars.Token) -> None:
    """Reset the trace context using the token from set_current_trace."""
    _current_trace.reset(token)
