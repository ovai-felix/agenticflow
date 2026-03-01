"""Tests for registry.py."""

from __future__ import annotations

from typing import Any

import pytest

from agent_tools.base import Tool, ToolCategory, ToolParameter, ToolResult


class ReadOnlyTool(Tool):
    @property
    def name(self) -> str:
        return "readonly_tool"

    @property
    def description(self) -> str:
        return "A read-only tool"

    @property
    def parameters(self) -> list[ToolParameter]:
        return [ToolParameter(name="input", type="string", description="Input")]

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.SEARCH

    async def execute(self, **kwargs: Any) -> ToolResult:
        return ToolResult(success=True, data={"echo": kwargs["input"]})


class WriteTool(Tool):
    @property
    def name(self) -> str:
        return "write_tool"

    @property
    def description(self) -> str:
        return "A write tool"

    @property
    def parameters(self) -> list[ToolParameter]:
        return [ToolParameter(name="data", type="string", description="Data")]

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.COMPUTE

    @property
    def read_only(self) -> bool:
        return False

    async def execute(self, **kwargs: Any) -> ToolResult:
        return ToolResult(success=True, data={"written": kwargs["data"]})


class TestToolRegistry:
    def test_register_and_get(self, registry):
        tool = ReadOnlyTool()
        registry.register(tool)
        assert registry.get("readonly_tool") is tool

    def test_register_duplicate(self, registry):
        registry.register(ReadOnlyTool())
        with pytest.raises(ValueError, match="already registered"):
            registry.register(ReadOnlyTool())

    def test_get_not_found(self, registry):
        with pytest.raises(KeyError, match="not found"):
            registry.get("nonexistent")

    def test_list_tools(self, registry):
        registry.register(ReadOnlyTool())
        registry.register(WriteTool())
        tools = registry.list_tools()
        assert len(tools) == 2

    def test_get_schemas(self, registry):
        registry.register(ReadOnlyTool())
        schemas = registry.get_schemas("anthropic")
        assert len(schemas) == 1
        assert schemas[0]["name"] == "readonly_tool"

    def test_validate_input_valid(self, registry):
        registry.register(ReadOnlyTool())
        registry.validate_input("readonly_tool", {"input": "hello"})

    def test_validate_input_invalid(self, registry):
        registry.register(ReadOnlyTool())
        with pytest.raises(Exception):
            registry.validate_input("readonly_tool", {"input": 123})

    async def test_execute_readonly(self, registry):
        registry.register(ReadOnlyTool())
        result = await registry.execute("readonly_tool", {"input": "test"})
        assert result.success is True
        assert result.data == {"echo": "test"}

    async def test_execute_write_with_approval(self, registry):
        registry.register(WriteTool())
        result = await registry.execute("write_tool", {"data": "hello"})
        assert result.success is True

    async def test_execute_write_with_rejection(self, reject_registry):
        reject_registry.register(WriteTool())
        result = await reject_registry.execute("write_tool", {"data": "hello"})
        assert result.success is False
        assert "rejected" in result.error.lower()

    async def test_execute_validation_error(self, registry):
        registry.register(ReadOnlyTool())
        result = await registry.execute("readonly_tool", {})
        assert result.success is False
        assert "Validation error" in result.error

    async def test_execute_logs(self, registry, tool_logger):
        registry.register(ReadOnlyTool())
        await registry.execute("readonly_tool", {"input": "test"})
        assert len(tool_logger.history) == 1
        assert tool_logger.history[0].tool_name == "readonly_tool"
