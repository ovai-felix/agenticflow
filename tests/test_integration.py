"""Integration tests: full pipeline with all tools."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from agent_tools import (
    AutoApproveHandler,
    AutoRejectHandler,
    ToolLogger,
    ToolRegistry,
)
from agent_tools.sandbox.executor import SandboxExecutor
from agent_tools.tools.code_interpreter import CodeInterpreterTool
from agent_tools.tools.file_reader import FileReaderTool
from agent_tools.tools.notification import NotificationTool
from agent_tools.tools.web_search import WebSearchTool


@pytest.fixture
def full_registry(tmp_dir, fixtures_dir):
    """Registry with all 4 tools registered."""
    logger = ToolLogger()
    registry = ToolRegistry(
        confirmation_handler=AutoApproveHandler(),
        tool_logger=logger,
    )
    registry.register(FileReaderTool(root_dir=str(fixtures_dir)))
    registry.register(WebSearchTool(api_key="test-key"))
    registry.register(CodeInterpreterTool(sandbox=SandboxExecutor(output_dir=tmp_dir)))
    registry.register(NotificationTool())
    return registry


class TestSchemaGeneration:
    def test_anthropic_schemas(self, full_registry):
        schemas = full_registry.get_schemas("anthropic")
        assert len(schemas) == 4
        for s in schemas:
            assert "name" in s
            assert "description" in s
            assert "input_schema" in s

    def test_openai_schemas(self, full_registry):
        schemas = full_registry.get_schemas("openai")
        assert len(schemas) == 4
        for s in schemas:
            assert s["type"] == "function"
            assert "function" in s

    def test_ollama_schemas(self, full_registry):
        schemas = full_registry.get_schemas("ollama")
        assert len(schemas) == 4
        # Ollama uses same format as OpenAI
        for s in schemas:
            assert s["type"] == "function"


class TestFullPipeline:
    async def test_file_reader_pipeline(self, full_registry, sample_txt):
        result = await full_registry.execute("file_reader", {"file_path": "sample.txt"})
        assert result.success is True
        assert "Hello" in result.data["content"]

    async def test_code_interpreter_pipeline(self, full_registry):
        result = await full_registry.execute("code_interpreter", {"code": "print(2 + 2)"})
        assert result.success is True
        assert "4" in result.data["stdout"]

    async def test_notification_webhook_pipeline(self, full_registry):
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.raise_for_status = lambda: None

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post.return_value = mock_response
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_cls.return_value = mock_client

            result = await full_registry.execute(
                "notification",
                {
                    "method": "webhook",
                    "recipient": "https://hooks.example.com/test",
                    "subject": "Test",
                    "body": "Hello",
                },
            )
            assert result.success is True

    async def test_validation_error_pipeline(self, full_registry):
        result = await full_registry.execute("file_reader", {})
        assert result.success is False
        assert "Validation error" in result.error


class TestConfirmationGate:
    async def test_approve_allows_execution(self, tmp_dir):
        logger = ToolLogger()
        registry = ToolRegistry(confirmation_handler=AutoApproveHandler(), tool_logger=logger)
        registry.register(CodeInterpreterTool(sandbox=SandboxExecutor(output_dir=tmp_dir)))
        result = await registry.execute("code_interpreter", {"code": "print('ok')"})
        assert result.success is True
        assert logger.history[0].confirmed is True

    async def test_reject_blocks_execution(self, tmp_dir):
        logger = ToolLogger()
        registry = ToolRegistry(confirmation_handler=AutoRejectHandler(), tool_logger=logger)
        registry.register(CodeInterpreterTool(sandbox=SandboxExecutor(output_dir=tmp_dir)))
        result = await registry.execute("code_interpreter", {"code": "print('ok')"})
        assert result.success is False
        assert "rejected" in result.error.lower()
        assert logger.history[0].confirmed is False

    async def test_readonly_skips_confirmation(self, full_registry):
        """Read-only tools should not trigger confirmation."""
        await full_registry.execute("web_search", {"query": "test"})
        # Will fail due to API key, but confirmation should not be involved
        log = full_registry.logger.history[-1]
        assert log.confirmed is None  # None = confirmation not requested


class TestLogging:
    async def test_execution_trace(self, full_registry, sample_txt):
        await full_registry.execute("file_reader", {"file_path": "sample.txt"})
        await full_registry.execute("code_interpreter", {"code": "print(1)"})

        trace = full_registry.logger.get_trace()
        assert len(trace) == 2
        assert trace[0]["tool_name"] == "file_reader"
        assert trace[1]["tool_name"] == "code_interpreter"
        assert trace[0]["result"]["success"] is True

    async def test_logger_clear(self, full_registry, sample_txt):
        await full_registry.execute("file_reader", {"file_path": "sample.txt"})
        full_registry.logger.clear()
        assert len(full_registry.logger.history) == 0
