"""Tests for notification.py."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch


class TestNotificationTool:
    def test_properties(self, notification):
        assert notification.name == "notification"
        assert notification.read_only is False
        assert notification.category.value == "notification"

    async def test_webhook_success(self, notification):
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.raise_for_status = lambda: None

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post.return_value = mock_response
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_cls.return_value = mock_client

            result = await notification.execute(
                method="webhook",
                recipient="https://hooks.example.com/test",
                subject="Test",
                body="Hello",
            )
            assert result.success is True
            assert result.data["method"] == "webhook"
            assert result.data["status_code"] == 200

    async def test_webhook_failure(self, notification):
        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post.side_effect = Exception("Connection refused")
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_cls.return_value = mock_client

            result = await notification.execute(
                method="webhook",
                recipient="https://hooks.example.com/test",
                subject="Test",
                body="Hello",
            )
            assert result.success is False
            assert "Connection refused" in result.error

    async def test_email_no_credentials(self, notification):
        with patch.dict("os.environ", {}, clear=True):
            result = await notification.execute(
                method="email",
                recipient="user@example.com",
                subject="Test",
                body="Hello",
            )
            assert result.success is False
            assert "SMTP" in result.error

    async def test_unknown_method(self, notification):
        result = await notification.execute(
            method="sms",
            recipient="+1234567890",
            subject="Test",
            body="Hello",
        )
        assert result.success is False
        assert "Unknown method" in result.error

    def test_json_schema(self, notification):
        schema = notification.json_schema()
        assert "method" in schema["properties"]
        assert "recipient" in schema["properties"]
        assert "subject" in schema["properties"]
        assert "body" in schema["properties"]
        assert schema["properties"]["method"]["enum"] == ["webhook", "email"]
