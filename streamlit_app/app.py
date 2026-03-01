"""Main Streamlit application: page config, layout, component wiring."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="Agentic Workflow",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main():
    """Wire together all Streamlit components."""
    from streamlit_app.api_client import AgentAPIClient
    from streamlit_app.components.chat import render_chat
    from streamlit_app.components.confirm_modal import render_confirm_modal
    from streamlit_app.components.sidebar import render_sidebar
    from streamlit_app.components.trace_viewer import render_trace_viewer

    # Initialize session state
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = None
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "llm_provider" not in st.session_state:
        st.session_state["llm_provider"] = "claude"
    if "pending_confirmation" not in st.session_state:
        st.session_state["pending_confirmation"] = None

    # Check API health
    client = AgentAPIClient()
    api_healthy = client.health()

    # Render sidebar
    render_sidebar()

    # Main content area
    st.title("Agentic Workflow")

    if not api_healthy:
        st.warning(
            "Agent API is not available. Please start the API server with: "
            "`uvicorn agent_api.app:app --reload`"
        )

    # Confirmation modal (if pending)
    render_confirm_modal()

    # Chat interface
    render_chat()

    # Trace viewer
    render_trace_viewer()


if __name__ == "__main__":
    main()
