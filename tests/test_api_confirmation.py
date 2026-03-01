"""Tests for APIConfirmationHandler unit behavior."""

from __future__ import annotations

import asyncio

from agent_api.confirmation import APIConfirmationHandler


class TestAPIConfirmationHandler:
    async def test_resolve_approved(self):
        handler = APIConfirmationHandler(timeout=5.0)

        async def _request():
            return await handler.request_confirmation(
                "notification", {"to": "test@example.com"}, "Send email", session_id="s1"
            )

        task = asyncio.create_task(_request())
        await asyncio.sleep(0.05)

        assert handler.has_pending("s1")
        assert handler.resolve("s1", approved=True)

        result = await task
        assert result is True
        assert not handler.has_pending("s1")

    async def test_resolve_rejected(self):
        handler = APIConfirmationHandler(timeout=5.0)

        async def _request():
            return await handler.request_confirmation(
                "notification", {}, "Send", session_id="s2"
            )

        task = asyncio.create_task(_request())
        await asyncio.sleep(0.05)

        handler.resolve("s2", approved=False)
        result = await task
        assert result is False

    async def test_timeout_auto_rejects(self):
        handler = APIConfirmationHandler(timeout=0.1)

        result = await handler.request_confirmation(
            "notification", {}, "Send", session_id="s3"
        )
        assert result is False
        assert not handler.has_pending("s3")

    async def test_no_pending_resolve_returns_false(self):
        handler = APIConfirmationHandler()
        assert handler.resolve("nonexistent", approved=True) is False

    async def test_has_pending_false_initially(self):
        handler = APIConfirmationHandler()
        assert handler.has_pending("any") is False

    async def test_get_pending_info(self):
        handler = APIConfirmationHandler(timeout=5.0)

        async def _request():
            return await handler.request_confirmation(
                "notification", {"to": "a@b.com"}, "Send email", session_id="s4"
            )

        task = asyncio.create_task(_request())
        await asyncio.sleep(0.05)

        info = handler.get_pending_info("s4")
        assert info is not None
        assert info["tool_name"] == "notification"
        assert info["args"]["to"] == "a@b.com"

        handler.resolve("s4", approved=True)
        await task

    async def test_get_pending_info_none_when_no_pending(self):
        handler = APIConfirmationHandler()
        assert handler.get_pending_info("nope") is None

    async def test_double_resolve_second_returns_false(self):
        handler = APIConfirmationHandler(timeout=5.0)

        async def _request():
            return await handler.request_confirmation(
                "test", {}, "desc", session_id="s5"
            )

        task = asyncio.create_task(_request())
        await asyncio.sleep(0.05)

        assert handler.resolve("s5", approved=True) is True
        assert handler.resolve("s5", approved=False) is False

        await task
