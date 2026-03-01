"""Tests for agent_memory/memory_manager.py — sliding window + context injection."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock

from agent_core.llm.base import LLMResponse
from agent_core.state import Message
from agent_memory.config import MemorySettings
from agent_memory.memory_manager import MemoryManager
from agent_memory.models import SessionRecord


def _make_record(
    num_messages: int = 0,
    working_memory: str = "",
    structured_data: dict | None = None,
) -> SessionRecord:
    now = datetime.now(tz=UTC)
    messages: list[Message] = []
    for i in range(num_messages):
        if i % 2 == 0:
            messages.append(Message(role="user", content=f"Question {i // 2}"))
        else:
            messages.append(Message(role="assistant", content=f"Answer {i // 2}"))
    return SessionRecord(
        session_id="test-sess",
        created_at=now,
        updated_at=now,
        llm_provider="claude",
        accumulated_working_memory=working_memory,
        accumulated_structured_data=structured_data or {},
        messages=messages,
    )


def _mock_llm(content: str = "Summary of conversation.") -> AsyncMock:
    mock = AsyncMock()
    mock.provider_name = "claude"
    mock.chat.return_value = LLMResponse(
        content=content,
        tool_calls=[],
        input_tokens=100,
        output_tokens=50,
        model="mock",
    )
    mock.get_cost = lambda inp, out: 0.001
    return mock


class TestNeedsSummarization:
    def test_below_threshold(self):
        mgr = MemoryManager(settings=MemorySettings(max_turns_before_summary=20))
        record = _make_record(num_messages=10)
        assert mgr.needs_summarization(record) is False

    def test_at_threshold(self):
        mgr = MemoryManager(settings=MemorySettings(max_turns_before_summary=20))
        record = _make_record(num_messages=40)  # exactly 20 turns * 2
        assert mgr.needs_summarization(record) is False

    def test_above_threshold(self):
        mgr = MemoryManager(settings=MemorySettings(max_turns_before_summary=20))
        record = _make_record(num_messages=42)  # 21 turns
        assert mgr.needs_summarization(record) is True

    def test_ignores_system_messages(self):
        mgr = MemoryManager(settings=MemorySettings(max_turns_before_summary=5))
        record = _make_record(num_messages=10)
        # Add a system message — should not count
        record = record.model_copy(
            update={
                "messages": [
                    Message(role="system", content="Summary"),
                    *record.messages,
                ]
            }
        )
        assert mgr.needs_summarization(record) is False


class TestSummarizeAndCompress:
    async def test_compresses_messages(self):
        settings = MemorySettings(max_turns_before_summary=5)
        mgr = MemoryManager(settings=settings)
        # 20 messages = 10 turns, threshold = 5 turns → needs compression
        record = _make_record(num_messages=20)
        llm = _mock_llm("Compressed summary of early conversation.")

        result = await mgr.summarize_and_compress(record, llm)

        # Should have: 1 system summary + 5 recent messages (keep_count = 5)
        assert result.messages[0]["role"] == "system"
        assert "Compressed summary" in result.messages[0]["content"]
        assert len(result.messages) == 1 + settings.max_turns_before_summary
        assert result.conversation_summary == "Compressed summary of early conversation."

    async def test_calls_llm_once(self):
        settings = MemorySettings(max_turns_before_summary=5)
        mgr = MemoryManager(settings=settings)
        record = _make_record(num_messages=20)
        llm = _mock_llm()

        await mgr.summarize_and_compress(record, llm)
        llm.chat.assert_called_once()

    async def test_preserves_recent_messages(self):
        settings = MemorySettings(max_turns_before_summary=4)
        mgr = MemoryManager(settings=settings)
        record = _make_record(num_messages=12)  # 6 turns
        llm = _mock_llm()

        result = await mgr.summarize_and_compress(record, llm)

        # Last 4 messages should be preserved verbatim
        recent = result.messages[1:]  # skip system summary
        assert len(recent) == 4
        # These should be the last 4 from the original
        orig_last_4 = record.messages[-4:]
        for r, o in zip(recent, orig_last_4):
            assert r["content"] == o["content"]


class TestBuildInitialStateWithContext:
    def test_injects_working_memory(self):
        mgr = MemoryManager()
        record = _make_record(working_memory="Paris is the capital of France")

        state = mgr.build_initial_state_with_context(
            query="What is its population?",
            record=record,
            llm_provider="claude",
        )

        assert state["working_memory"] == "Paris is the capital of France"

    def test_injects_structured_data(self):
        mgr = MemoryManager()
        record = _make_record(structured_data={"capital": "Paris"})

        state = mgr.build_initial_state_with_context(
            query="More info",
            record=record,
            llm_provider="claude",
        )

        assert state["structured_data"] == {"capital": "Paris"}

    def test_prepends_prior_messages(self):
        mgr = MemoryManager()
        record = _make_record(num_messages=4)  # 2 user + 2 assistant

        state = mgr.build_initial_state_with_context(
            query="Follow-up question",
            record=record,
            llm_provider="claude",
        )

        # Prior 4 messages + 1 new user query
        assert len(state["messages"]) == 5
        assert state["messages"][-1]["content"] == "Follow-up question"
        assert state["messages"][0]["content"] == "Question 0"

    def test_empty_session_just_has_query(self):
        mgr = MemoryManager()
        record = _make_record()

        state = mgr.build_initial_state_with_context(
            query="First question",
            record=record,
            llm_provider="gpt4o",
        )

        assert len(state["messages"]) == 1
        assert state["messages"][0]["content"] == "First question"
        assert state["llm_provider"] == "gpt4o"


class TestExtractTurnResult:
    def test_appends_turn(self):
        mgr = MemoryManager()
        record = _make_record()
        completed = {
            "final_answer": "The answer is 42.",
            "working_memory": "Found the answer",
            "structured_data": {"answer": 42},
            "total_tokens": 200,
            "total_cost": 0.003,
            "messages": [
                Message(role="user", content="What?"),
                Message(role="assistant", content="42."),
            ],
        }

        result = mgr.extract_turn_result(record, completed, "What?")

        assert len(result.turns) == 1
        assert result.turns[0].query == "What?"
        assert result.turns[0].final_answer == "The answer is 42."
        assert result.accumulated_working_memory == "Found the answer"
        assert result.accumulated_structured_data == {"answer": 42}

    def test_appends_only_new_messages(self):
        mgr = MemoryManager()
        record = _make_record(num_messages=2)  # Has 2 prior messages

        completed = {
            "messages": [
                # First 2 are the prior messages (injected by context builder)
                Message(role="user", content="Question 0"),
                Message(role="assistant", content="Answer 0"),
                # New messages from this turn
                Message(role="user", content="New question"),
                Message(role="assistant", content="New answer"),
            ],
            "working_memory": "Updated",
            "structured_data": {},
            "total_tokens": 100,
            "total_cost": 0.001,
        }

        result = mgr.extract_turn_result(record, completed, "New question")

        # Original 2 + 2 new = 4 total
        assert len(result.messages) == 4
        assert result.messages[2]["content"] == "New question"
        assert result.messages[3]["content"] == "New answer"

    def test_merges_structured_data(self):
        mgr = MemoryManager()
        record = _make_record(structured_data={"existing": "data"})

        completed = {
            "structured_data": {"new_key": "new_val"},
            "working_memory": "",
            "messages": [],
            "total_tokens": 0,
            "total_cost": 0.0,
        }

        result = mgr.extract_turn_result(record, completed, "q")
        assert result.accumulated_structured_data == {
            "existing": "data",
            "new_key": "new_val",
        }

    def test_preserves_working_memory_if_empty(self):
        mgr = MemoryManager()
        record = _make_record(working_memory="Prior knowledge")

        completed = {
            "working_memory": "",
            "structured_data": {},
            "messages": [],
            "total_tokens": 0,
            "total_cost": 0.0,
        }

        result = mgr.extract_turn_result(record, completed, "q")
        assert result.accumulated_working_memory == "Prior knowledge"
