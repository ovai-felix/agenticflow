"""Core abstractions for the tool layer."""

from __future__ import annotations

import time
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ToolCategory(StrEnum):
    SEARCH = "search"
    COMPUTE = "compute"
    FILE = "file"
    NOTIFICATION = "notification"


@dataclass(frozen=True)
class ToolParameter:
    name: str
    type: str  # "string", "integer", "number", "boolean", "array", "object"
    description: str
    required: bool = True
    default: Any = None
    enum: list[str] | None = None
    items: dict[str, Any] | None = None  # For array types

    def to_json_schema(self) -> dict[str, Any]:
        schema: dict[str, Any] = {
            "type": self.type,
            "description": self.description,
        }
        if self.enum is not None:
            schema["enum"] = self.enum
        if self.items is not None:
            schema["items"] = self.items
        if self.default is not None:
            schema["default"] = self.default
        return schema


@dataclass(frozen=True)
class ToolResult:
    success: bool
    data: Any = None
    error: str | None = None
    latency_ms: float = 0.0
    requires_confirmation: bool = False
    retryable: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class Tool(ABC):
    """Base class for all tools."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def description(self) -> str: ...

    @property
    @abstractmethod
    def parameters(self) -> list[ToolParameter]: ...

    @property
    @abstractmethod
    def category(self) -> ToolCategory: ...

    @property
    def read_only(self) -> bool:
        return True

    @property
    def timeout_seconds(self) -> float:
        return 30.0

    @abstractmethod
    async def execute(self, **kwargs: Any) -> ToolResult:
        """Subclasses implement tool-specific logic here."""
        ...

    async def run(self, **kwargs: Any) -> ToolResult:
        """Public entry point. Enforces timeout, measures latency, wraps exceptions."""
        import asyncio

        start = time.monotonic()
        try:
            result = await asyncio.wait_for(
                self.execute(**kwargs),
                timeout=self.timeout_seconds,
            )
            elapsed = (time.monotonic() - start) * 1000
            return ToolResult(
                success=result.success,
                data=result.data,
                error=result.error,
                latency_ms=elapsed,
                requires_confirmation=result.requires_confirmation,
                retryable=result.retryable,
                metadata=result.metadata,
            )
        except TimeoutError:
            elapsed = (time.monotonic() - start) * 1000
            return ToolResult(
                success=False,
                error=f"Tool '{self.name}' timed out after {self.timeout_seconds}s",
                latency_ms=elapsed,
                metadata={"timed_out": True},
            )
        except Exception as exc:
            elapsed = (time.monotonic() - start) * 1000
            return ToolResult(
                success=False,
                error=f"{type(exc).__name__}: {exc}",
                latency_ms=elapsed,
                metadata={"traceback": traceback.format_exc()},
            )

    def json_schema(self) -> dict[str, Any]:
        """Generate JSON Schema from parameters list."""
        properties: dict[str, Any] = {}
        required: list[str] = []
        for param in self.parameters:
            properties[param.name] = param.to_json_schema()
            if param.required:
                required.append(param.name)
        schema: dict[str, Any] = {
            "type": "object",
            "properties": properties,
        }
        if required:
            schema["required"] = required
        schema["additionalProperties"] = False
        return schema
