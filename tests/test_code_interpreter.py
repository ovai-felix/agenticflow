"""Tests for code_interpreter.py."""

from __future__ import annotations


class TestCodeInterpreterTool:
    def test_properties(self, code_interpreter):
        assert code_interpreter.name == "code_interpreter"
        assert code_interpreter.read_only is False
        assert code_interpreter.category.value == "compute"

    async def test_simple_execution(self, code_interpreter):
        result = await code_interpreter.run(code="print('hello world')")
        assert result.success is True
        assert "hello world" in result.data["stdout"]

    async def test_math_computation(self, code_interpreter):
        result = await code_interpreter.run(code="import math\nprint(math.sqrt(144))")
        assert result.success is True
        assert "12" in result.data["stdout"]

    async def test_blocked_import_os(self, code_interpreter):
        result = await code_interpreter.run(code="import os\nprint(os.getcwd())")
        assert result.success is False
        assert "not allowed" in result.error.lower() or "Import" in result.error

    async def test_blocked_import_subprocess(self, code_interpreter):
        result = await code_interpreter.run(code="import subprocess")
        assert result.success is False

    async def test_blocked_import_socket(self, code_interpreter):
        result = await code_interpreter.run(code="import socket")
        assert result.success is False

    async def test_syntax_error(self, code_interpreter):
        result = await code_interpreter.run(code="def foo(")
        assert result.success is False

    async def test_runtime_error(self, code_interpreter):
        result = await code_interpreter.run(code="1/0")
        assert result.success is False
        assert "ZeroDivision" in result.error

    async def test_timeout(self, sandbox):
        from agent_tools.sandbox.executor import SandboxExecutor
        from agent_tools.tools.code_interpreter import CodeInterpreterTool

        short_sandbox = SandboxExecutor(output_dir=sandbox.output_dir, timeout=1.0)
        tool = CodeInterpreterTool(sandbox=short_sandbox)
        result = await tool.run(code="import time\ntime.sleep(10)")
        assert result.success is False
        assert "timed out" in result.error.lower()

    def test_json_schema(self, code_interpreter):
        schema = code_interpreter.json_schema()
        assert "code" in schema["properties"]
        assert "description" in schema["properties"]
