"""Shared fixtures for tests."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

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
def tool_logger():
    return ToolLogger()


@pytest.fixture
def auto_approve():
    return AutoApproveHandler()


@pytest.fixture
def auto_reject():
    return AutoRejectHandler()


@pytest.fixture
def registry(auto_approve, tool_logger):
    return ToolRegistry(confirmation_handler=auto_approve, tool_logger=tool_logger)


@pytest.fixture
def reject_registry(auto_reject, tool_logger):
    return ToolRegistry(confirmation_handler=auto_reject, tool_logger=tool_logger)


@pytest.fixture
def tmp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield d


@pytest.fixture
def fixtures_dir():
    return Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_csv(fixtures_dir):
    path = fixtures_dir / "sample.csv"
    path.parent.mkdir(exist_ok=True)
    path.write_text("name,age,city\nAlice,30,NYC\nBob,25,LA\nCharlie,35,Chicago\n")
    return path


@pytest.fixture
def sample_json(fixtures_dir):
    path = fixtures_dir / "sample.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"key": "value", "items": [1, 2, 3]}, indent=2))
    return path


@pytest.fixture
def sample_txt(fixtures_dir):
    path = fixtures_dir / "sample.txt"
    path.parent.mkdir(exist_ok=True)
    path.write_text("Hello, this is a sample text file.\nLine 2.\nLine 3.\n")
    return path


@pytest.fixture
def sample_md(fixtures_dir):
    path = fixtures_dir / "sample.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text("# Title\n\nSome **markdown** content.\n")
    return path


@pytest.fixture
def file_reader(fixtures_dir):
    return FileReaderTool(root_dir=str(fixtures_dir))


@pytest.fixture
def web_search():
    return WebSearchTool(api_key="test-key")


@pytest.fixture
def sandbox(tmp_dir):
    return SandboxExecutor(output_dir=tmp_dir, timeout=10.0)


@pytest.fixture
def code_interpreter(sandbox):
    return CodeInterpreterTool(sandbox=sandbox)


@pytest.fixture
def notification():
    return NotificationTool()
