"""Tests for web_search.py."""

from __future__ import annotations

from unittest.mock import MagicMock, patch


class TestWebSearchTool:
    def test_properties(self, web_search):
        assert web_search.name == "web_search"
        assert web_search.read_only is True
        assert web_search.category.value == "search"

    async def test_no_api_key(self):
        from agent_tools.tools.web_search import WebSearchTool

        tool = WebSearchTool(api_key="")
        result = await tool.run(query="test")
        assert result.success is False
        assert "TAVILY_API_KEY" in result.error

    async def test_search_success(self, web_search):
        mock_response = {
            "results": [
                {
                    "title": "Test Result",
                    "url": "https://example.com",
                    "content": "Test content",
                    "score": 0.95,
                }
            ]
        }
        mock_client = MagicMock()
        mock_client.search.return_value = mock_response

        with (
            patch.dict(
                "sys.modules",
                {"tavily": MagicMock(TavilyClient=MagicMock(return_value=mock_client))},
            ),
            patch("agent_tools.tools.web_search.asyncio.to_thread", return_value=mock_response),
        ):
            result = await web_search.execute(query="test query")
            assert result.success is True
            assert result.data["count"] == 1
            assert result.data["results"][0]["title"] == "Test Result"

    async def test_search_with_mock(self, web_search):
        """Test search by mocking the entire execute method flow."""
        from agent_tools.base import ToolResult

        expected = ToolResult(
            success=True,
            data={
                "query": "test",
                "results": [{"title": "Result", "url": "https://example.com"}],
                "count": 1,
            },
        )
        with patch.object(web_search, "execute", return_value=expected):
            result = await web_search.run(query="test")
            assert result.success is True
            assert result.data["count"] == 1

    def test_json_schema(self, web_search):
        schema = web_search.json_schema()
        assert "query" in schema["properties"]
        assert "max_results" in schema["properties"]
        assert "search_depth" in schema["properties"]
        assert schema["required"] == ["query"]

    def test_parameters(self, web_search):
        params = web_search.parameters
        names = [p.name for p in params]
        assert "query" in names
        assert "max_results" in names
        assert "search_depth" in names
