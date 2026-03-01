"""Tests for file_reader.py."""

from __future__ import annotations


class TestFileReaderTool:
    def test_properties(self, file_reader):
        assert file_reader.name == "file_reader"
        assert file_reader.read_only is True
        assert file_reader.category.value == "file"

    async def test_read_csv(self, file_reader, sample_csv):
        result = await file_reader.run(file_path="sample.csv")
        assert result.success is True
        assert "Alice" in result.data["content"]
        assert result.data["file_type"] == ".csv"

    async def test_read_json(self, file_reader, sample_json):
        result = await file_reader.run(file_path="sample.json")
        assert result.success is True
        assert "value" in result.data["content"]

    async def test_read_txt(self, file_reader, sample_txt):
        result = await file_reader.run(file_path="sample.txt")
        assert result.success is True
        assert "Hello" in result.data["content"]

    async def test_read_md(self, file_reader, sample_md):
        result = await file_reader.run(file_path="sample.md")
        assert result.success is True
        assert "Title" in result.data["content"]

    async def test_path_traversal_blocked(self, file_reader):
        result = await file_reader.run(file_path="../../../etc/passwd")
        assert result.success is False
        assert "traversal" in result.error.lower() or "not allowed" in result.error.lower()

    async def test_file_not_found(self, file_reader):
        result = await file_reader.run(file_path="nonexistent.txt")
        assert result.success is False
        assert "not found" in result.error.lower()

    async def test_unsupported_type(self, file_reader, fixtures_dir):
        path = fixtures_dir / "test.xyz"
        path.write_text("content")
        result = await file_reader.run(file_path="test.xyz")
        assert result.success is False
        assert "Unsupported" in result.error

    async def test_truncation(self, fixtures_dir):
        from agent_tools.tools.file_reader import FileReaderTool

        reader = FileReaderTool(root_dir=str(fixtures_dir), max_tokens=10)
        path = fixtures_dir / "large.txt"
        path.write_text("x" * 1000)
        result = await reader.run(file_path="large.txt")
        assert result.success is True
        assert "[truncated]" in result.data["content"]

    def test_json_schema(self, file_reader):
        schema = file_reader.json_schema()
        assert "file_path" in schema["properties"]
