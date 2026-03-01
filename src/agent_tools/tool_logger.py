"""Structured execution logging for tools."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import structlog

from .base import ToolResult

logger = structlog.get_logger(__name__)


@dataclass
class ExecutionRecord:
    tool_name: str
    args: dict[str, Any]
    result: ToolResult
    confirmed: bool | None = None  # None for read-only tools


class ToolLogger:
    """Logs every tool execution via structlog and maintains in-memory history."""

    def __init__(self) -> None:
        self._history: list[ExecutionRecord] = []

    def log_execution(
        self,
        tool_name: str,
        args: dict[str, Any],
        result: ToolResult,
        confirmed: bool | None = None,
    ) -> None:
        record = ExecutionRecord(tool_name=tool_name, args=args, result=result, confirmed=confirmed)
        self._history.append(record)
        logger.info(
            "tool_executed",
            tool_name=tool_name,
            success=result.success,
            latency_ms=round(result.latency_ms, 2),
            error=result.error,
            confirmed=confirmed,
        )

        try:
            from agent_trace.collector import TraceCollector

            TraceCollector.record_tool_call(
                tool_name=tool_name,
                args=args,
                result_data=asdict(result),
                latency_ms=result.latency_ms,
                success=result.success,
                error=result.error,
            )
        except ImportError:
            pass

    @property
    def history(self) -> list[ExecutionRecord]:
        return list(self._history)

    def get_trace(self) -> list[dict[str, Any]]:
        """Return execution history as serializable dicts for trace building."""
        trace = []
        for record in self._history:
            trace.append(
                {
                    "tool_name": record.tool_name,
                    "args": record.args,
                    "result": asdict(record.result),
                    "confirmed": record.confirmed,
                }
            )
        return trace

    def clear(self) -> None:
        self._history.clear()
