"""Tests for agent_memory/models.py — serialization round-trips."""

from __future__ import annotations

from datetime import UTC, datetime

from agent_core.state import Message
from agent_memory.models import SessionRecord, TurnRecord


class TestTurnRecord:
    def test_create(self):
        now = datetime.now(tz=UTC)
        turn = TurnRecord(
            turn_index=0,
            query="What is Python?",
            final_answer="A programming language.",
            working_memory_snapshot="Python is a language",
            structured_data_snapshot={"topic": "Python"},
            token_usage=150,
            cost=0.002,
            completed_at=now,
        )
        assert turn.turn_index == 0
        assert turn.query == "What is Python?"
        assert turn.final_answer == "A programming language."
        assert turn.token_usage == 150
        assert turn.completed_at == now

    def test_defaults(self):
        now = datetime.now(tz=UTC)
        turn = TurnRecord(turn_index=0, query="test", completed_at=now)
        assert turn.final_answer is None
        assert turn.working_memory_snapshot == ""
        assert turn.structured_data_snapshot == {}
        assert turn.token_usage == 0
        assert turn.cost == 0.0


class TestSessionRecord:
    def _make_record(self) -> SessionRecord:
        now = datetime.now(tz=UTC)
        return SessionRecord(
            session_id="test-session-1",
            created_at=now,
            updated_at=now,
            llm_provider="claude",
            accumulated_working_memory="Some facts",
            accumulated_structured_data={"key": "value"},
            messages=[
                Message(role="user", content="Hello"),
                Message(role="assistant", content="Hi there"),
            ],
        )

    def test_create(self):
        record = self._make_record()
        assert record.session_id == "test-session-1"
        assert record.llm_provider == "claude"
        assert record.accumulated_working_memory == "Some facts"
        assert len(record.messages) == 2

    def test_defaults(self):
        now = datetime.now(tz=UTC)
        record = SessionRecord(
            session_id="x", created_at=now, updated_at=now
        )
        assert record.llm_provider == "claude"
        assert record.turns == []
        assert record.accumulated_working_memory == ""
        assert record.accumulated_structured_data == {}
        assert record.conversation_summary == ""
        assert record.messages == []

    def test_round_trip_serialization(self):
        record = self._make_record()
        data = record.to_redis_bytes()
        assert isinstance(data, bytes)

        restored = SessionRecord.from_redis_bytes(data)
        assert restored.session_id == record.session_id
        assert restored.llm_provider == record.llm_provider
        assert restored.accumulated_working_memory == record.accumulated_working_memory
        assert restored.accumulated_structured_data == record.accumulated_structured_data
        assert len(restored.messages) == len(record.messages)
        assert restored.messages[0]["content"] == "Hello"

    def test_round_trip_with_turns(self):
        record = self._make_record()
        now = datetime.now(tz=UTC)
        turn = TurnRecord(
            turn_index=0,
            query="Hello",
            final_answer="Hi",
            completed_at=now,
        )
        updated = record.model_copy(update={"turns": [turn]})

        data = updated.to_redis_bytes()
        restored = SessionRecord.from_redis_bytes(data)
        assert len(restored.turns) == 1
        assert restored.turns[0].query == "Hello"
        assert restored.turns[0].final_answer == "Hi"

    def test_model_copy_preserves_fields(self):
        record = self._make_record()
        updated = record.model_copy(
            update={
                "accumulated_working_memory": "Updated facts",
                "accumulated_structured_data": {"new_key": "new_value"},
            }
        )
        assert updated.accumulated_working_memory == "Updated facts"
        assert updated.accumulated_structured_data == {"new_key": "new_value"}
        # Original unchanged
        assert record.accumulated_working_memory == "Some facts"
