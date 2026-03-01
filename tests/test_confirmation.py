"""Tests for confirmation.py."""

from __future__ import annotations

from agent_tools.confirmation import (
    AutoApproveHandler,
    AutoRejectHandler,
    ConfirmationHandler,
)


class TestAutoApproveHandler:
    async def test_always_approves(self):
        handler = AutoApproveHandler()
        result = await handler.request_confirmation("tool", {"key": "val"}, "desc")
        assert result is True

    def test_is_confirmation_handler(self):
        assert isinstance(AutoApproveHandler(), ConfirmationHandler)


class TestAutoRejectHandler:
    async def test_always_rejects(self):
        handler = AutoRejectHandler()
        result = await handler.request_confirmation("tool", {}, "desc")
        assert result is False

    def test_is_confirmation_handler(self):
        assert isinstance(AutoRejectHandler(), ConfirmationHandler)
