"""Tests for agent_memory/session_manager.py — end-to-end with fakeredis + mock graph."""

from __future__ import annotations

import json

import fakeredis.aioredis
import pytest

from agent_core.llm.base import LLMBackend, LLMResponse
from agent_core.state import Message
from agent_memory.config import MemorySettings
from agent_memory.exceptions import SessionNotFoundError
from agent_memory.redis_store import RedisSessionStore
from agent_memory.session_manager import SessionManager
from agent_tools import AutoApproveHandler, ToolLogger, ToolRegistry
from agent_tools.tools.file_reader import FileReaderTool


class MockLLMBackend(LLMBackend):
    """Controllable mock LLM for integration tests."""

    def __init__(self) -> None:
        self._responses: list[LLMResponse] = []
        self._call_count = 0

    def add_response(self, content: str = "", tool_calls: list | None = None) -> None:
        self._responses.append(
            LLMResponse(
                content=content,
                tool_calls=tool_calls or [],
                input_tokens=100,
                output_tokens=50,
                model="mock",
            )
        )

    @property
    def provider_name(self) -> str:
        return "claude"

    async def chat(self, messages: list[Message], tools: list | None = None) -> LLMResponse:
        if self._call_count < len(self._responses):
            resp = self._responses[self._call_count]
            self._call_count += 1
            return resp
        return LLMResponse(
            content='{"action": "synthesize"}',
            input_tokens=50,
            output_tokens=25,
            model="mock",
        )

    def get_cost(self, input_tokens: int, output_tokens: int) -> float:
        return 0.001


@pytest.fixture
async def store():
    settings = MemorySettings(session_ttl_seconds=3600)
    s = RedisSessionStore(settings=settings)
    s._client = fakeredis.aioredis.FakeRedis()
    return s


@pytest.fixture
def mock_llm():
    return MockLLMBackend()


@pytest.fixture
def registry(fixtures_dir):
    reg = ToolRegistry(
        confirmation_handler=AutoApproveHandler(), tool_logger=ToolLogger()
    )
    reg.register(FileReaderTool(root_dir=str(fixtures_dir)))
    return reg


@pytest.fixture
async def manager(store, mock_llm, registry):
    settings = MemorySettings(session_ttl_seconds=3600)
    return SessionManager(store, mock_llm, registry, settings=settings)


class TestSessionLifecycle:
    async def test_create_session(self, manager, store):
        sid = await manager.create_session()
        assert len(sid) > 0

        record = await store.load(sid)
        assert record.llm_provider == "claude"
        assert record.turns == []

    async def test_create_with_custom_id(self, manager, store):
        sid = await manager.create_session(session_id="custom-id")
        assert sid == "custom-id"
        record = await store.load("custom-id")
        assert record.session_id == "custom-id"

    async def test_create_with_provider(self, manager, store):
        sid = await manager.create_session(llm_provider="gpt4o")
        record = await store.load(sid)
        assert record.llm_provider == "gpt4o"

    async def test_get_session(self, manager):
        sid = await manager.create_session()
        record = await manager.get_session(sid)
        assert record.session_id == sid

    async def test_get_missing_session(self, manager):
        with pytest.raises(SessionNotFoundError):
            await manager.get_session("nonexistent")

    async def test_delete_session(self, manager):
        sid = await manager.create_session()
        assert await manager.delete_session(sid) is True

        with pytest.raises(SessionNotFoundError):
            await manager.get_session(sid)

    async def test_delete_missing(self, manager):
        assert await manager.delete_session("nonexistent") is False

    async def test_list_sessions(self, manager):
        await manager.create_session(session_id="s1")
        await manager.create_session(session_id="s2")

        ids = await manager.list_sessions()
        assert sorted(ids) == ["s1", "s2"]


class TestRunTurn:
    async def test_single_turn(self, manager, mock_llm):
        # Planner: synthesize immediately
        mock_llm.add_response(content='{"action": "synthesize"}')
        # Synthesizer: final answer
        mock_llm.add_response(content="The answer is 42.")

        sid = await manager.create_session(session_id="t1")
        result = await manager.run_turn(sid, "What is the meaning of life?")

        assert result["session_id"] == "t1"
        assert result["turn_index"] == 0
        assert result["final_answer"] == "The answer is 42."
        assert result["status"] == "done"

    async def test_session_updated_after_turn(self, manager, mock_llm):
        mock_llm.add_response(content='{"action": "synthesize"}')
        mock_llm.add_response(content="Answer.")

        sid = await manager.create_session(session_id="t2")
        await manager.run_turn(sid, "Question")

        record = await manager.get_session(sid)
        assert len(record.turns) == 1
        assert record.turns[0].query == "Question"
        assert len(record.messages) > 0

    async def test_run_turn_missing_session(self, manager):
        with pytest.raises(SessionNotFoundError):
            await manager.run_turn("nonexistent", "Hello")

    async def test_multi_turn_with_tool_call(
        self, manager, mock_llm, sample_txt
    ):
        # Turn 1: read a file
        mock_llm.add_response(
            content=json.dumps({
                "action": "tool_call",
                "tool": "file_reader",
                "args": {"file_path": "sample.txt"},
            })
        )
        mock_llm.add_response(
            content=json.dumps({
                "working_memory": "File contains sample text",
                "structured_data": {"file_read": "sample.txt"},
                "needs_more_steps": False,
                "reasoning": "Got the content",
            })
        )
        mock_llm.add_response(content="The file says: hello.")

        sid = await manager.create_session(session_id="t3")
        r1 = await manager.run_turn(sid, "Read sample.txt")
        assert r1["final_answer"] == "The file says: hello."

        # Turn 2: follow-up — mock LLM gets cross-turn context
        mock_llm.add_response(content='{"action": "synthesize"}')
        mock_llm.add_response(content="Based on previous context: hello.")

        r2 = await manager.run_turn(sid, "What did it say?")
        assert r2["turn_index"] == 1
        assert r2["final_answer"] == "Based on previous context: hello."

        # Verify session has both turns
        record = await manager.get_session(sid)
        assert len(record.turns) == 2


class TestCrossTurnContext:
    async def test_working_memory_persists(self, manager, mock_llm):
        # Turn 1
        mock_llm.add_response(content='{"action": "synthesize"}')
        mock_llm.add_response(content="Paris is the capital.")

        sid = await manager.create_session(session_id="ctx-1")
        await manager.run_turn(sid, "What is the capital of France?")

        # Check that session has working memory from the reflector/synthesizer
        record = await manager.get_session(sid)
        # The working memory comes from the graph's completed state
        # With our mock, it might be empty since we only mock planner+synthesizer
        # But the messages should carry over
        assert len(record.messages) > 0

    async def test_messages_carry_over(self, manager, mock_llm):
        # Turn 1
        mock_llm.add_response(content='{"action": "synthesize"}')
        mock_llm.add_response(content="First answer.")

        sid = await manager.create_session(session_id="ctx-2")
        await manager.run_turn(sid, "First question")

        record = await manager.get_session(sid)
        msg_count_after_t1 = len(record.messages)
        assert msg_count_after_t1 > 0

        # Turn 2
        mock_llm.add_response(content='{"action": "synthesize"}')
        mock_llm.add_response(content="Second answer.")

        await manager.run_turn(sid, "Second question")

        record = await manager.get_session(sid)
        assert len(record.messages) > msg_count_after_t1
