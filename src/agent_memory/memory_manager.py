"""Memory management: sliding window summarization and cross-turn context injection."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from agent_core.llm.base import LLMBackend
from agent_core.state import AgentState, Message, make_initial_state
from agent_memory.config import MemorySettings
from agent_memory.models import SessionRecord, TurnRecord

SUMMARIZATION_PROMPT = """\
You are summarizing a multi-turn AI conversation for compact storage.
Below is the conversation history so far. Produce a dense, factual summary \
that captures: the user's goals, key findings, decisions made, and any \
open questions. The summary will be used as context for future turns.

Conversation history:
{history}

Summary (plain text, 200-400 words):"""


class MemoryManager:
    """Handles sliding window compression and cross-turn state injection."""

    def __init__(self, settings: MemorySettings | None = None) -> None:
        self._settings = settings or MemorySettings()

    def needs_summarization(self, record: SessionRecord) -> bool:
        """True if the message list has exceeded the sliding window threshold."""
        # Each turn produces ~2 messages (user + assistant), so threshold * 2
        non_system = [m for m in record.messages if m.get("role") != "system"]
        return len(non_system) > self._settings.max_turns_before_summary * 2

    async def summarize_and_compress(
        self,
        record: SessionRecord,
        llm: LLMBackend,
    ) -> SessionRecord:
        """Summarize older messages and keep recent turns verbatim.

        Returns a new SessionRecord with compressed message history.
        """
        keep_count = self._settings.max_turns_before_summary  # messages to keep
        non_system = [m for m in record.messages if m.get("role") != "system"]

        to_summarize = non_system[:-keep_count]
        to_keep = non_system[-keep_count:]

        # Build text for summarization
        history_text = "\n".join(
            f"{m['role'].upper()}: {m.get('content', '')[:500]}" for m in to_summarize
        )

        summary_messages: list[Message] = [
            Message(role="user", content=SUMMARIZATION_PROMPT.format(history=history_text))
        ]
        response = await llm.chat(summary_messages)
        summary_text = response.content

        # Replace old messages with summary + recent messages
        compressed: list[Message] = [
            Message(
                role="system",
                content=f"[Conversation summary up to this point]\n{summary_text}",
            ),
            *to_keep,
        ]

        return record.model_copy(
            update={
                "messages": compressed,
                "conversation_summary": summary_text,
            }
        )

    def build_initial_state_with_context(
        self,
        query: str,
        record: SessionRecord,
        llm_provider: str,
        max_steps: int = 5,
    ) -> AgentState:
        """Build AgentState for a new turn with cross-turn context injected."""
        state = make_initial_state(query, llm_provider=llm_provider, max_steps=max_steps)

        # Inject accumulated cross-turn memory
        state["working_memory"] = record.accumulated_working_memory
        state["structured_data"] = dict(record.accumulated_structured_data)

        # Prepend prior conversation history before the new user query
        if record.messages:
            prior = list(record.messages)
            state["messages"] = [*prior, *state["messages"]]

        return state

    def extract_turn_result(
        self,
        record: SessionRecord,
        completed_state: dict[str, Any],
        query: str,
    ) -> SessionRecord:
        """Extract results from completed graph run and update session record."""
        turn = TurnRecord(
            turn_index=len(record.turns),
            query=query,
            final_answer=completed_state.get("final_answer"),
            working_memory_snapshot=completed_state.get("working_memory", ""),
            structured_data_snapshot=dict(completed_state.get("structured_data", {})),
            token_usage=completed_state.get("total_tokens", 0),
            cost=completed_state.get("total_cost", 0.0),
            completed_at=datetime.now(tz=UTC),
        )

        # Merge working memory and structured data
        new_wm = completed_state.get("working_memory", "") or record.accumulated_working_memory
        new_sd = {
            **record.accumulated_structured_data,
            **completed_state.get("structured_data", {}),
        }

        # Append only new messages from this turn (not the prepended history)
        prior_count = len(record.messages)
        all_messages = completed_state.get("messages", [])
        new_messages_this_turn = all_messages[prior_count:]
        updated_messages = [*record.messages, *new_messages_this_turn]

        return record.model_copy(
            update={
                "turns": [*record.turns, turn],
                "accumulated_working_memory": new_wm,
                "accumulated_structured_data": new_sd,
                "messages": updated_messages,
                "updated_at": datetime.now(tz=UTC),
            }
        )
