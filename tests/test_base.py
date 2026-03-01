"""Tests for base.py core abstractions."""

from __future__ import annotations

from typing import Any

import pytest

from agent_tools.base import Tool, ToolCategory, ToolParameter, ToolResult


class DummyTool(Tool):
    @property
    def name(self) -> str:
        return "dummy"

    @property
    def description(self) -> str:
        return "A dummy tool for testing"

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(name="query", type="string", description="A query"),
            ToolParameter(
                name="count", type="integer", description="Count", required=False, default=5
            ),
        ]

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.SEARCH

    async def execute(self, **kwargs: Any) -> ToolResult:
        return ToolResult(success=True, data={"echo": kwargs.get("query")})


class FailingTool(Tool):
    @property
    def name(self) -> str:
        return "failing"

    @property
    def description(self) -> str:
        return "Always fails"

    @property
    def parameters(self) -> list[ToolParameter]:
        return []

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.COMPUTE

    async def execute(self, **kwargs: Any) -> ToolResult:
        raise RuntimeError("Intentional failure")


class TestToolResult:
    def test_success_result(self):
        r = ToolResult(success=True, data={"key": "val"})
        assert r.success is True
        assert r.data == {"key": "val"}
        assert r.error is None
        assert r.latency_ms == 0.0

    def test_error_result(self):
        r = ToolResult(success=False, error="Something went wrong")
        assert r.success is False
        assert r.error == "Something went wrong"

    def test_frozen(self):
        r = ToolResult(success=True)
        with pytest.raises(AttributeError):
            r.success = False  # type: ignore[misc]


class TestToolParameter:
    def test_to_json_schema_basic(self):
        p = ToolParameter(name="q", type="string", description="Query")
        schema = p.to_json_schema()
        assert schema == {"type": "string", "description": "Query"}

    def test_to_json_schema_with_enum(self):
        p = ToolParameter(
            name="depth", type="string", description="Depth", enum=["basic", "advanced"]
        )
        schema = p.to_json_schema()
        assert schema["enum"] == ["basic", "advanced"]

    def test_to_json_schema_with_default(self):
        p = ToolParameter(name="n", type="integer", description="N", required=False, default=10)
        schema = p.to_json_schema()
        assert schema["default"] == 10


class TestToolCategory:
    def test_values(self):
        assert ToolCategory.SEARCH.value == "search"
        assert ToolCategory.COMPUTE.value == "compute"
        assert ToolCategory.FILE.value == "file"
        assert ToolCategory.NOTIFICATION.value == "notification"


class TestTool:
    async def test_run_success(self):
        tool = DummyTool()
        result = await tool.run(query="hello")
        assert result.success is True
        assert result.data == {"echo": "hello"}
        assert result.latency_ms > 0

    async def test_run_wraps_exception(self):
        tool = FailingTool()
        result = await tool.run()
        assert result.success is False
        assert "RuntimeError" in result.error
        assert result.latency_ms > 0
        assert "traceback" in result.metadata

    def test_json_schema(self):
        tool = DummyTool()
        schema = tool.json_schema()
        assert schema["type"] == "object"
        assert "query" in schema["properties"]
        assert "count" in schema["properties"]
        assert schema["required"] == ["query"]
        assert schema["additionalProperties"] is False

    def test_defaults(self):
        tool = DummyTool()
        assert tool.read_only is True
        assert tool.timeout_seconds == 30.0
