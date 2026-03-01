"""Trace viewer component: Mermaid diagram embed with cost/latency metrics."""

from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components

from streamlit_app.api_client import AgentAPIClient


def render_trace_viewer():
    """Render an expandable trace viewer for the last agent response."""
    chat_history = st.session_state.get("chat_history", [])
    if not chat_history:
        return

    # Find the last assistant message with a trace_id
    last_trace_id = None
    for msg in reversed(chat_history):
        if msg.get("role") == "assistant" and msg.get("trace_id"):
            last_trace_id = msg["trace_id"]
            break

    if not last_trace_id:
        return

    with st.expander("View Execution Trace", expanded=False):
        client = AgentAPIClient()
        try:
            trace_data = client.get_trace(last_trace_id)

            # Metrics row
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Spans", trace_data.get("span_count", 0))
            with col2:
                tokens = trace_data.get("total_tokens_in", 0) + trace_data.get(
                    "total_tokens_out", 0
                )
                st.metric("Tokens", tokens)
            with col3:
                st.metric("Cost", f"${trace_data.get('total_cost_usd', 0):.4f}")
            with col4:
                st.metric(
                    "Latency", f"{trace_data.get('total_latency_ms', 0):.0f}ms"
                )

            # Mermaid diagram
            mermaid_code = trace_data.get("mermaid", "")
            if mermaid_code:
                _render_mermaid(mermaid_code)
            else:
                st.info("No trace diagram available.")

        except Exception as exc:
            st.error(f"Failed to load trace: {exc}")


def _render_mermaid(mermaid_code: str) -> None:
    """Render a Mermaid diagram using mermaid.js CDN."""
    html = f"""
    <div class="mermaid">
    {mermaid_code}
    </div>
    <script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
    <script>
        mermaid.initialize({{ startOnLoad: true, theme: 'default' }});
    </script>
    """
    components.html(html, height=400, scrolling=True)
