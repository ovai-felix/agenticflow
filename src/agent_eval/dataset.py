"""Benchmark dataset: 15 custom queries + external dataset loaders."""

from __future__ import annotations

import json
from pathlib import Path

from agent_eval.models import BenchmarkQuery, QueryCategory

_CUSTOM_QUERIES: list[BenchmarkQuery] = [
    # --- Simple (4) ---
    BenchmarkQuery(
        query_id="simple-01",
        query="What is the current weather in San Francisco?",
        category=QueryCategory.SIMPLE,
        min_steps=1,
        expected_tools=["web_search"],
        ground_truth_answer="",
    ),
    BenchmarkQuery(
        query_id="simple-02",
        query="Calculate the factorial of 10 using Python.",
        category=QueryCategory.SIMPLE,
        min_steps=1,
        expected_tools=["code_interpreter"],
        ground_truth_answer="3628800",
    ),
    BenchmarkQuery(
        query_id="simple-03",
        query="Read the contents of sample.txt and summarize it.",
        category=QueryCategory.SIMPLE,
        min_steps=1,
        expected_tools=["file_reader"],
        ground_truth_answer="",
    ),
    BenchmarkQuery(
        query_id="simple-04",
        query="Search the web for the latest Python 3.12 release notes.",
        category=QueryCategory.SIMPLE,
        min_steps=1,
        expected_tools=["web_search"],
        ground_truth_answer="",
    ),
    # --- Medium (4) ---
    BenchmarkQuery(
        query_id="medium-01",
        query="Search for the population of Tokyo, then write Python code to compare it with New York City's population of 8.3 million.",
        category=QueryCategory.MEDIUM,
        min_steps=2,
        expected_tools=["web_search", "code_interpreter"],
        ground_truth_answer="",
    ),
    BenchmarkQuery(
        query_id="medium-02",
        query="Read sample.csv and compute the average age of all people listed.",
        category=QueryCategory.MEDIUM,
        min_steps=2,
        expected_tools=["file_reader", "code_interpreter"],
        ground_truth_answer="30",
    ),
    BenchmarkQuery(
        query_id="medium-03",
        query="Search for the current Bitcoin price, then calculate how many Bitcoins you could buy with $50,000.",
        category=QueryCategory.MEDIUM,
        min_steps=2,
        expected_tools=["web_search", "code_interpreter"],
        ground_truth_answer="",
    ),
    BenchmarkQuery(
        query_id="medium-04",
        query="Read sample.json and extract all items, then search the web for information about the first item.",
        category=QueryCategory.MEDIUM,
        min_steps=2,
        expected_tools=["file_reader", "web_search"],
        ground_truth_answer="",
    ),
    # --- Complex (4) ---
    BenchmarkQuery(
        query_id="complex-01",
        query="Research the top 3 programming languages by popularity in 2024, read sample.csv for team data, then write code to create a summary report combining both datasets.",
        category=QueryCategory.COMPLEX,
        min_steps=3,
        expected_tools=["web_search", "file_reader", "code_interpreter"],
        ground_truth_answer="",
    ),
    BenchmarkQuery(
        query_id="complex-02",
        query="Search for the GDP of the top 5 countries, write Python code to sort them, read sample.json for comparison data, and produce a final analysis.",
        category=QueryCategory.COMPLEX,
        min_steps=3,
        expected_tools=["web_search", "code_interpreter", "file_reader"],
        ground_truth_answer="",
    ),
    BenchmarkQuery(
        query_id="complex-03",
        query="Find the latest stock price of Apple, calculate the P/E ratio given earnings of $6.50 per share, search for analyst target prices, and compare.",
        category=QueryCategory.COMPLEX,
        min_steps=3,
        expected_tools=["web_search", "code_interpreter"],
        ground_truth_answer="",
    ),
    BenchmarkQuery(
        query_id="complex-04",
        query="Read sample.txt, search the web for similar content topics, write Python code to do sentiment analysis on the file content, and summarize findings.",
        category=QueryCategory.COMPLEX,
        min_steps=3,
        expected_tools=["file_reader", "web_search", "code_interpreter"],
        ground_truth_answer="",
    ),
    # --- Clarification (2) ---
    BenchmarkQuery(
        query_id="clarify-01",
        query="Send a notification.",
        category=QueryCategory.CLARIFICATION,
        min_steps=1,
        expected_tools=[],
        ground_truth_answer="",
    ),
    BenchmarkQuery(
        query_id="clarify-02",
        query="Analyze the data.",
        category=QueryCategory.CLARIFICATION,
        min_steps=1,
        expected_tools=[],
        ground_truth_answer="",
    ),
    # --- Write operation (1) ---
    BenchmarkQuery(
        query_id="write-01",
        query="Send an email notification to team@example.com with a summary of today's web search results about AI trends.",
        category=QueryCategory.WRITE_OP,
        min_steps=2,
        expected_tools=["web_search", "notification"],
        ground_truth_answer="",
    ),
]

# All known tool names used in benchmark queries
VALID_TOOL_NAMES = {"web_search", "code_interpreter", "file_reader", "notification"}


class BenchmarkDataset:
    """Provides access to benchmark query sets."""

    @staticmethod
    def get_custom_queries() -> list[BenchmarkQuery]:
        """Return the 15 hardcoded custom benchmark queries."""
        return list(_CUSTOM_QUERIES)

    @staticmethod
    def load_gaia_subset(fixtures_dir: Path | None = None) -> list[BenchmarkQuery]:
        """Load GAIA benchmark subset from fixtures JSON. Returns [] if absent."""
        path = (fixtures_dir or Path("tests/fixtures")) / "gaia_subset.json"
        if not path.exists():
            return []
        raw = json.loads(path.read_text())
        return [BenchmarkQuery.model_validate(q) for q in raw]

    @staticmethod
    def load_toolbench_subset(fixtures_dir: Path | None = None) -> list[BenchmarkQuery]:
        """Load ToolBench subset from fixtures JSON. Returns [] if absent."""
        path = (fixtures_dir or Path("tests/fixtures")) / "toolbench_subset.json"
        if not path.exists():
            return []
        raw = json.loads(path.read_text())
        return [BenchmarkQuery.model_validate(q) for q in raw]

    @staticmethod
    def get_full_benchmark(fixtures_dir: Path | None = None) -> list[BenchmarkQuery]:
        """Combine custom queries with any available external datasets."""
        queries = BenchmarkDataset.get_custom_queries()
        queries.extend(BenchmarkDataset.load_gaia_subset(fixtures_dir))
        queries.extend(BenchmarkDataset.load_toolbench_subset(fixtures_dir))
        return queries
