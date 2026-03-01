"""Sidebar component: session management and LLM provider selection."""

from __future__ import annotations

import streamlit as st


def render_sidebar():
    """Render the sidebar with session management and LLM selection."""
    with st.sidebar:
        st.title("Agent Settings")

        # LLM Provider selection
        provider = st.selectbox(
            "LLM Provider",
            options=["claude", "gpt4o", "llama3"],
            index=0,
            key="llm_provider_select",
        )
        st.session_state["llm_provider"] = provider

        st.divider()
        st.subheader("Sessions")

        # New session button
        if st.button("New Session", use_container_width=True):
            st.session_state["session_id"] = None
            st.session_state["chat_history"] = []
            st.rerun()

        # Session list
        if "session_list" in st.session_state:
            for sid in st.session_state["session_list"]:
                current = st.session_state.get("session_id", "")
                label = f"{'> ' if sid == current else ''}{sid[:12]}..."
                if st.button(label, key=f"session_{sid}", use_container_width=True):
                    st.session_state["session_id"] = sid
                    st.session_state["chat_history"] = []
                    st.rerun()

        st.divider()

        # Display current session info
        current_session = st.session_state.get("session_id")
        if current_session:
            st.caption(f"Session: {current_session[:16]}...")
        else:
            st.caption("No active session")
