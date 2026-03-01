"""Message format converters: canonical ↔ provider-specific formats."""

from __future__ import annotations

from typing import Any

from agent_core.state import Message, ToolCall

from .base import LLMResponse

# ── Anthropic ──────────────────────────────────────────────────────────────────


def to_anthropic_messages(
    messages: list[Message],
) -> tuple[str, list[dict[str, Any]]]:
    """Convert canonical messages to Anthropic format.

    Returns (system_text, api_messages). Anthropic requires the system message
    to be passed separately, not in the messages list.
    """
    system_text = ""
    api_messages: list[dict[str, Any]] = []

    for msg in messages:
        role = msg["role"]

        if role == "system":
            system_text = msg.get("content", "")
            continue

        if role == "assistant":
            content_blocks: list[dict[str, Any]] = []
            text = msg.get("content", "")
            if text:
                content_blocks.append({"type": "text", "text": text})
            for tc in msg.get("tool_calls", []):
                content_blocks.append({
                    "type": "tool_use",
                    "id": tc["id"],
                    "name": tc["name"],
                    "input": tc["args"],
                })
            api_messages.append({
                "role": "assistant",
                "content": content_blocks if content_blocks else text,
            })

        elif role == "tool":
            # Anthropic requires tool results inside a user message
            api_messages.append({
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": msg.get("tool_call_id", ""),
                        "content": msg.get("content", ""),
                    }
                ],
            })

        else:  # user
            api_messages.append({
                "role": "user",
                "content": msg.get("content", ""),
            })

    return system_text, api_messages


def from_anthropic_response(response: Any) -> LLMResponse:
    """Convert Anthropic API response to LLMResponse."""
    content = ""
    tool_calls: list[ToolCall] = []

    for block in response.content:
        if block.type == "text":
            content += block.text
        elif block.type == "tool_use":
            tool_calls.append(
                ToolCall(id=block.id, name=block.name, args=block.input)
            )

    return LLMResponse(
        content=content,
        tool_calls=tool_calls,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        model=response.model,
        raw={"stop_reason": response.stop_reason},
    )


# ── OpenAI ─────────────────────────────────────────────────────────────────────


def to_openai_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert canonical messages to OpenAI format."""
    api_messages: list[dict[str, Any]] = []

    for msg in messages:
        role = msg["role"]

        if role == "assistant" and msg.get("tool_calls"):
            oai_tool_calls = []
            for tc in msg["tool_calls"]:
                import json

                oai_tool_calls.append({
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": json.dumps(tc["args"]),
                    },
                })
            api_messages.append({
                "role": "assistant",
                "content": msg.get("content", ""),
                "tool_calls": oai_tool_calls,
            })

        elif role == "tool":
            api_messages.append({
                "role": "tool",
                "tool_call_id": msg.get("tool_call_id", ""),
                "content": msg.get("content", ""),
            })

        else:
            api_messages.append({
                "role": role,
                "content": msg.get("content", ""),
            })

    return api_messages


def from_openai_response(response: Any) -> LLMResponse:
    """Convert OpenAI ChatCompletion response to LLMResponse."""
    import json

    choice = response.choices[0]
    message = choice.message

    content = message.content or ""
    tool_calls: list[ToolCall] = []

    if message.tool_calls:
        for tc in message.tool_calls:
            try:
                args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                args = {}
            tool_calls.append(
                ToolCall(id=tc.id, name=tc.function.name, args=args)
            )

    return LLMResponse(
        content=content,
        tool_calls=tool_calls,
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
        model=response.model,
        raw={"finish_reason": choice.finish_reason},
    )


# ── Ollama ─────────────────────────────────────────────────────────────────────


def to_ollama_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert canonical messages to Ollama format (OpenAI-compatible)."""
    return to_openai_messages(messages)


def from_ollama_response(data: dict[str, Any]) -> LLMResponse:
    """Convert Ollama JSON response to LLMResponse."""
    import json

    message = data.get("message", {})
    content = message.get("content", "")
    tool_calls: list[ToolCall] = []

    for tc in message.get("tool_calls", []):
        func = tc.get("function", {})
        args = func.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = _repair_json(args)
        tool_calls.append(
            ToolCall(
                id=tc.get("id", f"call_{len(tool_calls)}"),
                name=func.get("name", ""),
                args=args if isinstance(args, dict) else {},
            )
        )

    # Ollama reports tokens differently
    input_tokens = data.get("prompt_eval_count", 0)
    output_tokens = data.get("eval_count", 0)

    return LLMResponse(
        content=content,
        tool_calls=tool_calls,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        model=data.get("model", ""),
    )


def _repair_json(text: str) -> dict[str, Any]:
    """Attempt to repair malformed JSON from Ollama/Llama 3."""
    import json
    import re

    # Pass 1: strip trailing commas before closing braces/brackets
    cleaned = re.sub(r",\s*([}\]])", r"\1", text)

    # Pass 2: replace Python literals with JSON equivalents
    cleaned = re.sub(r"\bTrue\b", "true", cleaned)
    cleaned = re.sub(r"\bFalse\b", "false", cleaned)
    cleaned = re.sub(r"\bNone\b", "null", cleaned)

    # Pass 3: single-quoted strings → double-quoted
    cleaned = re.sub(r"'([^']*)'", r'"\1"', cleaned)

    # Attempt parse
    try:
        result = json.loads(cleaned)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass

    # Pass 4: close truncated JSON (unclosed braces/brackets)
    open_braces = cleaned.count("{") - cleaned.count("}")
    open_brackets = cleaned.count("[") - cleaned.count("]")
    if open_braces > 0 or open_brackets > 0:
        closing = "]" * max(0, open_brackets) + "}" * max(0, open_braces)
        try:
            result = json.loads(cleaned + closing)
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass

    return {}
