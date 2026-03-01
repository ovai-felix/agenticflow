"""Tool registry: register, validate, confirm, execute, log."""

from __future__ import annotations

from typing import Any

import jsonschema

from .base import Tool, ToolResult
from .confirmation import AutoApproveHandler, ConfirmationHandler
from .schemas import format_tools_for_provider
from .tool_logger import ToolLogger


class ToolRegistry:
    def __init__(
        self,
        confirmation_handler: ConfirmationHandler | None = None,
        tool_logger: ToolLogger | None = None,
    ) -> None:
        self._tools: dict[str, Tool] = {}
        self._confirmation = confirmation_handler or AutoApproveHandler()
        self._logger = tool_logger or ToolLogger()

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name!r}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"Tool not found: {name!r}")
        return self._tools[name]

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def get_schemas(self, provider: str) -> list[dict[str, Any]]:
        return format_tools_for_provider(self.list_tools(), provider)

    def validate_input(self, tool_name: str, args: dict[str, Any]) -> None:
        """Validate args against the tool's JSON Schema. Raises ValidationError on failure."""
        tool = self.get(tool_name)
        schema = tool.json_schema()
        jsonschema.validate(instance=args, schema=schema)

    async def execute(self, tool_name: str, args: dict[str, Any]) -> ToolResult:
        """Full pipeline: lookup → validate → confirm → execute → log → return."""
        tool = self.get(tool_name)

        # Validate input
        try:
            self.validate_input(tool_name, args)
        except jsonschema.ValidationError as exc:
            result = ToolResult(success=False, error=f"Validation error: {exc.message}")
            self._logger.log_execution(tool_name, args, result)
            return result

        # Confirmation gate for non-read-only tools
        confirmed: bool | None = None
        if not tool.read_only:
            confirmed = await self._confirmation.request_confirmation(
                tool_name=tool.name,
                args=args,
                description=tool.description,
            )
            if not confirmed:
                result = ToolResult(
                    success=False,
                    error="Execution rejected by confirmation handler",
                    requires_confirmation=True,
                )
                self._logger.log_execution(tool_name, args, result, confirmed=False)
                return result

        # Execute
        result = await tool.run(**args)
        self._logger.log_execution(tool_name, args, result, confirmed=confirmed)
        return result

    @property
    def logger(self) -> ToolLogger:
        return self._logger
