"""CodeInterpreterTool: sandboxed Python code execution."""

from __future__ import annotations

from typing import Any

from ..base import Tool, ToolCategory, ToolParameter, ToolResult
from ..sandbox.executor import SandboxExecutor


class CodeInterpreterTool(Tool):
    def __init__(self, sandbox: SandboxExecutor | None = None) -> None:
        self._sandbox = sandbox or SandboxExecutor()

    @property
    def name(self) -> str:
        return "code_interpreter"

    @property
    def description(self) -> str:
        return "Execute Python code in a sandboxed environment"

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="code",
                type="string",
                description="Python code to execute",
            ),
            ToolParameter(
                name="description",
                type="string",
                description="Human-readable description of what the code does",
                required=False,
                default="",
            ),
        ]

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.COMPUTE

    @property
    def read_only(self) -> bool:
        return False

    @property
    def timeout_seconds(self) -> float:
        return self._sandbox.timeout

    async def execute(self, **kwargs: Any) -> ToolResult:
        code: str = kwargs["code"]

        result = await self._sandbox.execute(code)

        if result.timed_out:
            return ToolResult(
                success=False,
                error="Code execution timed out",
                metadata={"timed_out": True},
            )

        if result.error:
            return ToolResult(
                success=False,
                error=result.error,
                data={
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                },
            )

        return ToolResult(
            success=True,
            data={
                "stdout": result.stdout,
                "stderr": result.stderr,
                "return_value": result.return_value,
                "files_created": result.files_created,
            },
        )
