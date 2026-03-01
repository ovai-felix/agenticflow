"""Tests for schemas.py LLM schema formatters."""

from __future__ import annotations

from typing import Any

import pytest

from agent_tools.base import Tool, ToolCategory, ToolParameter, ToolResult
from agent_tools.schemas import (
    format_for_anthropic,
    format_for_ollama,
    format_for_openai,
    format_tools_for_provider,
)


class StubTool(Tool):
    @property
    def name(self) -> str:
        return "stub_tool"

    @property
    def description(self) -> str:
        return "A stub tool"

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(name="input", type="string", description="Input text"),
        ]

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.SEARCH

    async def execute(self, **kwargs: Any) -> ToolResult:
        return ToolResult(success=True)


class TestFormatForAnthropic:
    def test_format(self):
        tool = StubTool()
        schema = format_for_anthropic(tool)
        assert schema["name"] == "stub_tool"
        assert schema["description"] == "A stub tool"
        assert "input_schema" in schema
        assert schema["input_schema"]["type"] == "object"
        assert "input" in schema["input_schema"]["properties"]


class TestFormatForOpenAI:
    def test_format(self):
        tool = StubTool()
        schema = format_for_openai(tool)
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "stub_tool"
        assert schema["function"]["description"] == "A stub tool"
        assert "parameters" in schema["function"]


class TestFormatForOllama:
    def test_same_as_openai(self):
        tool = StubTool()
        openai_schema = format_for_openai(tool)
        ollama_schema = format_for_ollama(tool)
        assert openai_schema == ollama_schema


class TestFormatToolsForProvider:
    def test_anthropic(self):
        tools = [StubTool()]
        schemas = format_tools_for_provider(tools, "anthropic")
        assert len(schemas) == 1
        assert "input_schema" in schemas[0]

    def test_openai(self):
        tools = [StubTool()]
        schemas = format_tools_for_provider(tools, "openai")
        assert len(schemas) == 1
        assert schemas[0]["type"] == "function"

    def test_ollama(self):
        tools = [StubTool()]
        schemas = format_tools_for_provider(tools, "ollama")
        assert len(schemas) == 1
        assert schemas[0]["type"] == "function"

    def test_unknown_provider(self):
        with pytest.raises(ValueError, match="Unknown provider"):
            format_tools_for_provider([StubTool()], "unknown")

    def test_multiple_tools(self):
        tools = [StubTool(), StubTool()]
        schemas = format_tools_for_provider(tools, "anthropic")
        assert len(schemas) == 2
