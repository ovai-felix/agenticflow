"""WebSearchTool: search the web via Tavily API."""

from __future__ import annotations

import asyncio
import os
from typing import Any

from ..base import Tool, ToolCategory, ToolParameter, ToolResult


class WebSearchTool(Tool):
    def __init__(self, api_key: str | None = None) -> None:
        self._api_key = api_key or os.environ.get("TAVILY_API_KEY", "")

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return "Search the web for current information using Tavily"

    @property
    def parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="query",
                type="string",
                description="Search query",
            ),
            ToolParameter(
                name="max_results",
                type="integer",
                description="Maximum number of results to return",
                required=False,
                default=5,
            ),
            ToolParameter(
                name="search_depth",
                type="string",
                description="Search depth: basic or advanced",
                required=False,
                default="basic",
                enum=["basic", "advanced"],
            ),
        ]

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.SEARCH

    @property
    def read_only(self) -> bool:
        return True

    @property
    def timeout_seconds(self) -> float:
        return 10.0

    async def execute(self, **kwargs: Any) -> ToolResult:
        query: str = kwargs["query"]
        max_results: int = kwargs.get("max_results", 5)
        search_depth: str = kwargs.get("search_depth", "basic")

        if not self._api_key:
            return ToolResult(
                success=False,
                error="TAVILY_API_KEY not configured",
            )

        try:
            from tavily import TavilyClient

            client = TavilyClient(api_key=self._api_key)
            response = await asyncio.to_thread(
                client.search,
                query=query,
                max_results=max_results,
                search_depth=search_depth,
            )

            results = []
            for item in response.get("results", []):
                results.append(
                    {
                        "title": item.get("title", ""),
                        "url": item.get("url", ""),
                        "snippet": item.get("content", "")[:500],
                        "content": item.get("content", ""),
                        "score": item.get("score", 0.0),
                    }
                )

            return ToolResult(
                success=True,
                data={"query": query, "results": results, "count": len(results)},
            )
        except Exception as exc:
            error_msg = str(exc)
            # Retry once on rate limit
            if "rate" in error_msg.lower() or "429" in error_msg:
                await asyncio.sleep(2)
                try:
                    response = await asyncio.to_thread(
                        client.search,
                        query=query,
                        max_results=max_results,
                        search_depth=search_depth,
                    )
                    results = []
                    for item in response.get("results", []):
                        results.append(
                            {
                                "title": item.get("title", ""),
                                "url": item.get("url", ""),
                                "snippet": item.get("content", "")[:500],
                                "content": item.get("content", ""),
                                "score": item.get("score", 0.0),
                            }
                        )
                    return ToolResult(
                        success=True,
                        data={"query": query, "results": results, "count": len(results)},
                    )
                except Exception as retry_exc:
                    return ToolResult(success=False, error=f"Retry failed: {retry_exc}")

            return ToolResult(success=False, error=f"Web search failed: {exc}")
