"""Confirmation gate for tool execution."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ConfirmationHandler(Protocol):
    async def request_confirmation(
        self, tool_name: str, args: dict[str, Any], description: str
    ) -> bool: ...


class AutoApproveHandler:
    """Approves all confirmation requests. For testing."""

    async def request_confirmation(
        self, tool_name: str, args: dict[str, Any], description: str
    ) -> bool:
        return True


class AutoRejectHandler:
    """Rejects all confirmation requests. For testing."""

    async def request_confirmation(
        self, tool_name: str, args: dict[str, Any], description: str
    ) -> bool:
        return False


class CLIConfirmationHandler:
    """Prompts user in CLI for confirmation."""

    async def request_confirmation(
        self, tool_name: str, args: dict[str, Any], description: str
    ) -> bool:
        print("\n--- Confirmation Required ---")
        print(f"Tool: {tool_name}")
        print(f"Description: {description}")
        print(f"Arguments: {args}")
        response = input("Approve? [y/N]: ").strip().lower()
        return response in ("y", "yes")
