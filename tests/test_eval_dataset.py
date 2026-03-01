"""Tests for evaluation benchmark dataset."""

from __future__ import annotations

from agent_eval.dataset import VALID_TOOL_NAMES, BenchmarkDataset
from agent_eval.models import QueryCategory


class TestBenchmarkDataset:
    def test_custom_queries_count(self):
        queries = BenchmarkDataset.get_custom_queries()
        assert len(queries) == 15

    def test_all_categories_covered(self):
        queries = BenchmarkDataset.get_custom_queries()
        categories = {q.category for q in queries}
        assert QueryCategory.SIMPLE in categories
        assert QueryCategory.MEDIUM in categories
        assert QueryCategory.COMPLEX in categories
        assert QueryCategory.CLARIFICATION in categories
        assert QueryCategory.WRITE_OP in categories

    def test_category_counts(self):
        queries = BenchmarkDataset.get_custom_queries()
        by_cat = {}
        for q in queries:
            by_cat.setdefault(q.category, 0)
            by_cat[q.category] += 1
        assert by_cat[QueryCategory.SIMPLE] == 4
        assert by_cat[QueryCategory.MEDIUM] == 4
        assert by_cat[QueryCategory.COMPLEX] == 4
        assert by_cat[QueryCategory.CLARIFICATION] == 2
        assert by_cat[QueryCategory.WRITE_OP] == 1

    def test_unique_query_ids(self):
        queries = BenchmarkDataset.get_custom_queries()
        ids = [q.query_id for q in queries]
        assert len(ids) == len(set(ids))

    def test_all_queries_have_text(self):
        queries = BenchmarkDataset.get_custom_queries()
        for q in queries:
            assert len(q.query) > 0

    def test_min_steps_positive(self):
        queries = BenchmarkDataset.get_custom_queries()
        for q in queries:
            assert q.min_steps >= 1

    def test_valid_tool_names(self):
        queries = BenchmarkDataset.get_custom_queries()
        for q in queries:
            for tool_name in q.expected_tools:
                assert tool_name in VALID_TOOL_NAMES, (
                    f"Invalid tool '{tool_name}' in query {q.query_id}"
                )

    def test_complex_queries_have_multiple_tools(self):
        queries = BenchmarkDataset.get_custom_queries()
        for q in queries:
            if q.category == QueryCategory.COMPLEX:
                assert len(q.expected_tools) >= 2

    def test_gaia_absent_returns_empty(self, tmp_path):
        result = BenchmarkDataset.load_gaia_subset(tmp_path)
        assert result == []

    def test_toolbench_absent_returns_empty(self, tmp_path):
        result = BenchmarkDataset.load_toolbench_subset(tmp_path)
        assert result == []

    def test_gaia_loads_from_json(self, tmp_path):
        data = [
            {
                "query": "Test GAIA query",
                "category": "simple",
                "source": "gaia",
                "min_steps": 1,
                "expected_tools": ["web_search"],
            }
        ]
        import json

        (tmp_path / "gaia_subset.json").write_text(json.dumps(data))
        result = BenchmarkDataset.load_gaia_subset(tmp_path)
        assert len(result) == 1
        assert result[0].source == "gaia"

    def test_full_benchmark_includes_custom(self):
        full = BenchmarkDataset.get_full_benchmark()
        assert len(full) >= 15

    def test_source_field_default(self):
        queries = BenchmarkDataset.get_custom_queries()
        for q in queries:
            assert q.source == "custom"
