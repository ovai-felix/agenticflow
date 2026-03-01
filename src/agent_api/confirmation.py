"""API-based confirmation handler using asyncio.Future per session."""

from __future__ import annotations

import asyncio


class APIConfirmationHandler:
    """Confirmation handler for the API layer.

    Stores an asyncio.Future per session_id. When a tool requires confirmation,
    request_confirmation() awaits the future. The /agent/confirm endpoint
    resolves the future via resolve().
    """

    def __init__(self, timeout: float = 120.0) -> None:
        self._pending: dict[str, asyncio.Future[bool]] = {}
        self._timeout = timeout
        self._pending_info: dict[str, dict] = {}

    async def request_confirmation(
        self,
        tool_name: str,
        args: dict,
        description: str,
        session_id: str = "",
    ) -> bool:
        """Await user confirmation for a tool execution.

        Creates a Future and waits up to timeout seconds.
        Auto-rejects if timeout is reached.
        """
        loop = asyncio.get_running_loop()
        future: asyncio.Future[bool] = loop.create_future()
        self._pending[session_id] = future
        self._pending_info[session_id] = {
            "tool_name": tool_name,
            "args": args,
            "description": description,
        }

        try:
            result = await asyncio.wait_for(future, timeout=self._timeout)
            return result
        except TimeoutError:
            return False
        finally:
            self._pending.pop(session_id, None)
            self._pending_info.pop(session_id, None)

    def resolve(self, session_id: str, approved: bool) -> bool:
        """Resolve a pending confirmation. Returns True if a pending future was found."""
        future = self._pending.get(session_id)
        if future is None or future.done():
            return False
        future.set_result(approved)
        return True

    def has_pending(self, session_id: str) -> bool:
        """Check if a session has a pending confirmation."""
        future = self._pending.get(session_id)
        return future is not None and not future.done()

    def get_pending_info(self, session_id: str) -> dict | None:
        """Get info about the pending confirmation for a session."""
        if not self.has_pending(session_id):
            return None
        return self._pending_info.get(session_id)
