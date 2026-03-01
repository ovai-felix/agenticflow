"""Mermaid diagram generation from trace records."""

from __future__ import annotations

from agent_trace.models import SpanRecord, TraceRecord

_NODE_COLORS: dict[str, str] = {
    "planner": "blue",
    "executor": "green",
    "tool_call": "green",
    "reflector": "yellow",
    "synthesizer": "purple",
    "clarify": "purple",
}

_MERMAID_STYLES: dict[str, str] = {
    "blue": "fill:#4A90D9,stroke:#2C6AA0,color:#fff",
    "green": "fill:#5CB85C,stroke:#3E8E3E,color:#fff",
    "yellow": "fill:#F0AD4E,stroke:#D4952B,color:#000",
    "red": "fill:#D9534F,stroke:#B52B27,color:#fff",
    "purple": "fill:#9B59B6,stroke:#7D3C98,color:#fff",
}


class MermaidRenderer:
    """Generates Mermaid flowchart markdown from a TraceRecord."""

    @staticmethod
    def render(trace: TraceRecord) -> str:
        """Generate a Mermaid graph TD diagram from the trace."""
        lines = ["graph TD"]
        style_classes: dict[str, str] = {}

        # Start node
        query_preview = _escape(trace.query[:60])
        lines.append(f'    START(["{query_preview}"])')

        prev_id = "START"
        for i, span in enumerate(trace.spans):
            node_id = f"S{i}"
            color_key = _get_color_key(span)
            label = _build_label(span)
            lines.append(f'    {node_id}["{label}"]')
            lines.append(f"    {prev_id} --> {node_id}")
            style_classes[node_id] = color_key
            prev_id = node_id

        # End node
        cost_str = f"${trace.total_cost_usd:.4f}"
        latency_str = f"{trace.total_latency_ms:.0f}ms"
        lines.append(f'    FINISH(["{cost_str} | {latency_str}"])')
        lines.append(f"    {prev_id} --> FINISH")

        # Style definitions
        for color_name, style_str in _MERMAID_STYLES.items():
            class_name = f"cls_{color_name}"
            lines.append(f"    classDef {class_name} {style_str}")

        # Apply styles
        for node_id, color_key in style_classes.items():
            class_name = f"cls_{color_key}"
            lines.append(f"    class {node_id} {class_name}")

        return "\n".join(lines)


def _get_color_key(span: SpanRecord) -> str:
    """Determine color based on span name/kind."""
    if not span.success:
        return "red"
    return _NODE_COLORS.get(span.name, _NODE_COLORS.get(span.kind, "blue"))


def _build_label(span: SpanRecord) -> str:
    """Build a human-readable label for the span node."""
    latency_str = f"{span.latency_ms:.0f}ms"
    parts = [span.name, latency_str]
    if span.cost_usd > 0:
        parts.append(f"${span.cost_usd:.4f}")
    if span.tokens_in or span.tokens_out:
        parts.append(f"{span.tokens_in}/{span.tokens_out}tok")
    if span.error:
        parts.append(f"ERR: {_escape(span.error[:30])}")
    return " | ".join(parts)


def _escape(text: str) -> str:
    """Escape characters that would break Mermaid syntax."""
    return text.replace('"', "'").replace("\n", " ")
