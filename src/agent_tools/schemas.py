"""LLM schema formatters for tool definitions."""

from __future__ import annotations

from typing import Any

from .base import Tool


def format_for_anthropic(tool: Tool) -> dict[str, Any]:
    return {
        "name": tool.name,
        "description": tool.description,
        "input_schema": tool.json_schema(),
    }


def format_for_openai(tool: Tool) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.json_schema(),
        },
    }


def format_for_ollama(tool: Tool) -> dict[str, Any]:
    return format_for_openai(tool)


_FORMATTERS = {
    "anthropic": format_for_anthropic,
    "openai": format_for_openai,
    "ollama": format_for_ollama,
}


def format_tools_for_provider(tools: list[Tool], provider: str) -> list[dict[str, Any]]:
    formatter = _FORMATTERS.get(provider)
    if formatter is None:
        raise ValueError(f"Unknown provider: {provider!r}. Supported: {list(_FORMATTERS)}")
    return [formatter(tool) for tool in tools]
