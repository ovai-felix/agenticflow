"""Tests for LLM judge scoring."""

from __future__ import annotations

from dataclasses import dataclass, field

from agent_eval.judge import LLMJudge


class TestHeuristicMode:
    async def test_empty_answer_completion_zero(self):
        judge = LLMJudge()
        score, reasoning = await judge.score_task_completion("What is 2+2?", "")
        assert score == 0.0
        assert "Empty" in reasoning

    async def test_nonempty_answer_completion_half(self):
        judge = LLMJudge()
        score, reasoning = await judge.score_task_completion("What is 2+2?", "4")
        assert score == 0.5
        assert "heuristic" in reasoning.lower()

    async def test_timeout_completion_zero(self):
        judge = LLMJudge()
        score, _ = await judge.score_task_completion("test", "Query timed out")
        assert score == 0.0

    async def test_empty_answer_quality_one(self):
        judge = LLMJudge()
        score, _ = await judge.score_output_quality("test", "")
        assert score == 1.0

    async def test_nonempty_answer_quality_three(self):
        judge = LLMJudge()
        score, _ = await judge.score_output_quality("test", "Good answer here")
        assert score == 3.0

    async def test_timeout_quality_one(self):
        judge = LLMJudge()
        score, _ = await judge.score_output_quality("test", "Query timed out")
        assert score == 1.0

    async def test_whitespace_only_is_empty(self):
        judge = LLMJudge()
        score, _ = await judge.score_task_completion("test", "   \n  ")
        assert score == 0.0


class TestLLMMode:
    async def test_llm_completion_scoring(self):
        @dataclass
        class MockResponse:
            content: str = '{"score": 0.9, "reasoning": "Good answer"}'

        @dataclass
        class MockLLM:
            provider_name: str = "mock"

            async def chat(self, messages, tools=None):
                return MockResponse()

        judge = LLMJudge(judge_llm=MockLLM())
        score, reasoning = await judge.score_task_completion("test", "answer")
        assert score == 0.9
        assert reasoning == "Good answer"

    async def test_llm_quality_scoring(self):
        @dataclass
        class MockResponse:
            content: str = '{"score": 4.5, "reasoning": "Excellent"}'

        @dataclass
        class MockLLM:
            provider_name: str = "mock"

            async def chat(self, messages, tools=None):
                return MockResponse()

        judge = LLMJudge(judge_llm=MockLLM())
        score, reasoning = await judge.score_output_quality("test", "answer")
        assert score == 4.5

    async def test_llm_parse_error_fallback(self):
        @dataclass
        class MockResponse:
            content: str = "not json"

        @dataclass
        class MockLLM:
            provider_name: str = "mock"

            async def chat(self, messages, tools=None):
                return MockResponse()

        judge = LLMJudge(judge_llm=MockLLM())
        score, reasoning = await judge.score_task_completion("test", "answer")
        assert score == 0.5  # default fallback
        assert "Failed to parse" in reasoning
