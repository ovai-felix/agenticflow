"""Tests for agent_core/safety.py."""

from __future__ import annotations

from agent_core.safety import (
    check_tool_dedup,
    detect_cycle,
    make_cache_key,
    should_force_synthesis,
    store_tool_result,
)


class TestMakeCacheKey:
    def test_deterministic(self):
        key1 = make_cache_key("web_search", {"query": "test"})
        key2 = make_cache_key("web_search", {"query": "test"})
        assert key1 == key2

    def test_different_args(self):
        key1 = make_cache_key("web_search", {"query": "test1"})
        key2 = make_cache_key("web_search", {"query": "test2"})
        assert key1 != key2

    def test_different_tools(self):
        key1 = make_cache_key("web_search", {"query": "test"})
        key2 = make_cache_key("file_reader", {"query": "test"})
        assert key1 != key2

    def test_key_order_independent(self):
        key1 = make_cache_key("t", {"a": 1, "b": 2})
        key2 = make_cache_key("t", {"b": 2, "a": 1})
        assert key1 == key2


class TestToolDedup:
    def test_cache_miss(self):
        cache: dict = {}
        result = check_tool_dedup(cache, "web_search", {"query": "test"})
        assert result is None

    def test_cache_hit(self):
        cache: dict = {}
        result_dict = {"success": True, "data": {"results": []}}
        store_tool_result(cache, "web_search", {"query": "test"}, result_dict)
        cached = check_tool_dedup(cache, "web_search", {"query": "test"})
        assert cached is not None
        assert cached["success"] is True

    def test_different_args_no_hit(self):
        cache: dict = {}
        result_dict = {"success": True}
        store_tool_result(cache, "web_search", {"query": "test1"}, result_dict)
        cached = check_tool_dedup(cache, "web_search", {"query": "test2"})
        assert cached is None


class TestDetectCycle:
    def test_no_previous_plan(self):
        assert detect_cycle("plan A", None) is False

    def test_different_plans(self):
        assert detect_cycle("plan A", "plan B") is False

    def test_same_plan(self):
        assert detect_cycle("plan A", "plan A") is True

    def test_whitespace_handling(self):
        assert detect_cycle("plan A ", " plan A") is True


class TestShouldForceSynthesis:
    def test_under_limits(self):
        assert should_force_synthesis(2, 5, 10000) is False

    def test_at_max_steps(self):
        assert should_force_synthesis(5, 5, 10000) is True

    def test_over_max_steps(self):
        assert should_force_synthesis(6, 5, 10000) is True

    def test_over_token_budget(self):
        assert should_force_synthesis(2, 5, 60000) is True

    def test_custom_token_budget(self):
        assert should_force_synthesis(2, 5, 10000, token_budget=5000) is True

    def test_at_boundary(self):
        assert should_force_synthesis(4, 5, 50000) is False
        assert should_force_synthesis(4, 5, 50001) is True
