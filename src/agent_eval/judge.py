"""LLM-as-judge scoring for task completion and output quality."""

from __future__ import annotations

from typing import Any


class LLMJudge:
    """Score agent outputs using an LLM judge or heuristic fallback.

    When judge_llm is None, uses heuristic-only mode (no API calls, test-safe).
    """

    def __init__(self, judge_llm: Any | None = None) -> None:
        self._llm = judge_llm

    async def score_task_completion(
        self, query: str, answer: str
    ) -> tuple[float, str]:
        """Score task completion from 0.0 to 1.0.

        Returns (score, reasoning).
        """
        if self._llm is not None:
            return await self._llm_score_completion(query, answer)
        return self._heuristic_completion(query, answer)

    async def score_output_quality(
        self, query: str, answer: str
    ) -> tuple[float, str]:
        """Score output quality from 1.0 to 5.0.

        Returns (score, reasoning).
        """
        if self._llm is not None:
            return await self._llm_score_quality(query, answer)
        return self._heuristic_quality(query, answer)

    def _heuristic_completion(self, query: str, answer: str) -> tuple[float, str]:
        """Heuristic fallback: 0.0 for empty, 0.5 for non-empty."""
        if not answer or not answer.strip():
            return 0.0, "Empty answer"
        if "timed out" in answer.lower():
            return 0.0, "Query timed out"
        return 0.5, "Non-empty answer (heuristic)"

    def _heuristic_quality(self, query: str, answer: str) -> tuple[float, str]:
        """Heuristic fallback: 1.0 for empty, 3.0 for non-empty."""
        if not answer or not answer.strip():
            return 1.0, "Empty answer"
        if "timed out" in answer.lower():
            return 1.0, "Query timed out"
        return 3.0, "Non-empty answer (heuristic)"

    async def _llm_score_completion(
        self, query: str, answer: str
    ) -> tuple[float, str]:
        """Use LLM to score task completion."""
        prompt = (
            f"Rate how well this answer completes the task on a scale of 0.0 to 1.0.\n\n"
            f"Task: {query}\n\nAnswer: {answer}\n\n"
            f"Respond with ONLY a JSON object: {{\"score\": <float>, \"reasoning\": \"<text>\"}}"
        )
        from agent_core.state import Message

        messages = [Message(role="user", content=prompt)]
        response = await self._llm.chat(messages)
        return self._parse_score_response(response.content, default_score=0.5)

    async def _llm_score_quality(
        self, query: str, answer: str
    ) -> tuple[float, str]:
        """Use LLM to score output quality."""
        prompt = (
            f"Rate the quality of this answer on a scale of 1.0 to 5.0.\n\n"
            f"Task: {query}\n\nAnswer: {answer}\n\n"
            f"Respond with ONLY a JSON object: {{\"score\": <float>, \"reasoning\": \"<text>\"}}"
        )
        from agent_core.state import Message

        messages = [Message(role="user", content=prompt)]
        response = await self._llm.chat(messages)
        return self._parse_score_response(response.content, default_score=3.0)

    @staticmethod
    def _parse_score_response(
        content: str, default_score: float
    ) -> tuple[float, str]:
        """Parse a JSON score response from the LLM."""
        import json

        try:
            data = json.loads(content)
            score = float(data.get("score", default_score))
            reasoning = str(data.get("reasoning", ""))
            return score, reasoning
        except (json.JSONDecodeError, ValueError, TypeError):
            return default_score, f"Failed to parse LLM response: {content[:100]}"
