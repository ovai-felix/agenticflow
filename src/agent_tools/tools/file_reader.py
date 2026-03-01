"""FileReaderTool: reads PDF, CSV, JSON, TXT, and Markdown files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..base import Tool, ToolCategory, ToolParameter, ToolResult


class FileReaderTool(Tool):
    def __init__(self, root_dir: str = ".", max_tokens: int = 4000) -> None:
        self._root = Path(root_dir).resolve()
        self._max_chars = max_tokens * 4

    @property
    def name(self) -> str:
        return "file_reader"

    @property
    def description(self) -> str:
        return "Read and extract content from files (PDF, CSV, JSON, TXT, Markdown)"

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="file_path",
                type="string",
                description="Path to the file to read",
            ),
        ]

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.FILE

    @property
    def read_only(self) -> bool:
        return True

    @property
    def timeout_seconds(self) -> float:
        return 5.0

    def _validate_path(self, file_path: str) -> Path:
        if ".." in file_path:
            raise ValueError("Path traversal (..) is not allowed")
        resolved = (self._root / file_path).resolve()
        if not str(resolved).startswith(str(self._root)):
            raise ValueError("Path is outside allowed root directory")
        if not resolved.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        return resolved

    def _truncate(self, text: str) -> str:
        if len(text) > self._max_chars:
            return text[: self._max_chars] + "\n...[truncated]"
        return text

    def _read_pdf(self, path: Path) -> str:
        import fitz  # PyMuPDF

        doc = fitz.open(str(path))
        pages = []
        for page in doc:
            pages.append(page.get_text())
        doc.close()
        return "\n\n".join(pages)

    def _read_csv(self, path: Path) -> str:
        import pandas as pd

        df = pd.read_csv(path, nrows=100)
        schema = f"Columns: {list(df.columns)}\nShape: {df.shape}\nDtypes:\n{df.dtypes.to_string()}"
        preview = df.to_string(max_rows=20)
        return f"{schema}\n\nPreview:\n{preview}"

    def _read_json(self, path: Path) -> str:
        with open(path) as f:
            data = json.load(f)
        return json.dumps(data, indent=2)

    def _read_text(self, path: Path) -> str:
        return path.read_text(encoding="utf-8")

    async def execute(self, **kwargs: Any) -> ToolResult:
        file_path: str = kwargs["file_path"]
        try:
            path = self._validate_path(file_path)
        except (ValueError, FileNotFoundError) as exc:
            return ToolResult(success=False, error=str(exc))

        suffix = path.suffix.lower()
        try:
            if suffix == ".pdf":
                content = self._read_pdf(path)
            elif suffix == ".csv":
                content = self._read_csv(path)
            elif suffix == ".json":
                content = self._read_json(path)
            elif suffix in (".txt", ".md", ".markdown"):
                content = self._read_text(path)
            else:
                return ToolResult(
                    success=False,
                    error=f"Unsupported file type: {suffix}",
                )

            content = self._truncate(content)
            return ToolResult(
                success=True,
                data={"content": content, "file_path": str(path), "file_type": suffix},
            )
        except Exception as exc:
            return ToolResult(success=False, error=f"Failed to read file: {exc}")
