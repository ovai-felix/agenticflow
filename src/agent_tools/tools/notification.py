"""NotificationTool: send notifications via webhook or email."""

from __future__ import annotations

import os
from typing import Any

from ..base import Tool, ToolCategory, ToolParameter, ToolResult


class NotificationTool(Tool):
    @property
    def name(self) -> str:
        return "notification"

    @property
    def description(self) -> str:
        return "Send notifications via webhook (HTTP POST) or email (SMTP)"

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="method",
                type="string",
                description="Notification method",
                enum=["webhook", "email"],
            ),
            ToolParameter(
                name="recipient",
                type="string",
                description="Webhook URL or email address",
            ),
            ToolParameter(
                name="subject",
                type="string",
                description="Notification subject/title",
            ),
            ToolParameter(
                name="body",
                type="string",
                description="Notification body/content",
            ),
        ]

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.NOTIFICATION

    @property
    def timeout_seconds(self) -> float:
        return 10.0

    @property
    def read_only(self) -> bool:
        return False

    async def _send_webhook(self, url: str, subject: str, body: str) -> ToolResult:
        import httpx

        payload = {"subject": subject, "body": body}
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            return ToolResult(
                success=True,
                data={
                    "method": "webhook",
                    "status_code": response.status_code,
                    "recipient": url,
                },
            )

    async def _send_email(self, to: str, subject: str, body: str) -> ToolResult:
        from email.message import EmailMessage

        import aiosmtplib

        smtp_host = os.environ.get("SMTP_HOST", "smtp.gmail.com")
        smtp_port = int(os.environ.get("SMTP_PORT", "587"))
        smtp_user = os.environ.get("SMTP_USERNAME", "")
        smtp_pass = os.environ.get("SMTP_PASSWORD", "")
        smtp_from = os.environ.get("SMTP_FROM", smtp_user)

        if not smtp_user or not smtp_pass:
            return ToolResult(
                success=False,
                error="SMTP credentials not configured (SMTP_USERNAME, SMTP_PASSWORD)",
            )

        msg = EmailMessage()
        msg["From"] = smtp_from
        msg["To"] = to
        msg["Subject"] = subject
        msg.set_content(body)

        await aiosmtplib.send(
            msg,
            hostname=smtp_host,
            port=smtp_port,
            username=smtp_user,
            password=smtp_pass,
            start_tls=True,
        )

        return ToolResult(
            success=True,
            data={"method": "email", "recipient": to},
        )

    async def execute(self, **kwargs: Any) -> ToolResult:
        method: str = kwargs["method"]
        recipient: str = kwargs["recipient"]
        subject: str = kwargs["subject"]
        body: str = kwargs["body"]

        try:
            if method == "webhook":
                return await self._send_webhook(recipient, subject, body)
            elif method == "email":
                return await self._send_email(recipient, subject, body)
            else:
                return ToolResult(success=False, error=f"Unknown method: {method}")
        except Exception as exc:
            return ToolResult(
                success=False,
                error=f"Notification failed ({method}): {exc}",
            )
