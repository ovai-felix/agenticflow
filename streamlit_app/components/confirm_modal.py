"""Confirmation dialog for tool execution approval."""

from __future__ import annotations

import streamlit as st

from streamlit_app.api_client import AgentAPIClient


def render_confirm_modal():
    """Render a confirmation dialog if a tool requires approval."""
    pending = st.session_state.get("pending_confirmation")
    if not pending:
        return

    session_id = st.session_state.get("session_id", "")

    st.warning("A tool requires your approval to execute.")

    with st.container(border=True):
        st.subheader("Tool Confirmation Required")
        st.write(f"**Tool:** {pending.get('tool_name', 'Unknown')}")
        st.write(f"**Description:** {pending.get('description', '')}")

        args = pending.get("args", {})
        if args:
            st.json(args)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("Approve", type="primary", use_container_width=True):
                client = AgentAPIClient()
                try:
                    client.confirm(session_id=session_id, approved=True)
                    st.session_state["pending_confirmation"] = None
                    st.success("Tool execution approved.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to approve: {exc}")

        with col2:
            if st.button("Reject", use_container_width=True):
                client = AgentAPIClient()
                try:
                    client.confirm(session_id=session_id, approved=False)
                    st.session_state["pending_confirmation"] = None
                    st.info("Tool execution rejected.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to reject: {exc}")
