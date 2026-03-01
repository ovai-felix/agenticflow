"""Chat component: message history and input handling."""

from __future__ import annotations

import streamlit as st

from streamlit_app.api_client import AgentAPIClient


def render_chat():
    """Render the chat interface with message history and input."""
    # Initialize chat history
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    # Display chat messages
    for msg in st.session_state["chat_history"]:
        role = msg.get("role", "user")
        with st.chat_message(role):
            st.markdown(msg["content"])

            # Show metadata if available
            if msg.get("trace_id"):
                with st.expander("Details"):
                    st.caption(f"Trace: {msg['trace_id']}")
                    if msg.get("tokens"):
                        st.caption(f"Tokens: {msg['tokens']}")
                    if msg.get("cost"):
                        st.caption(f"Cost: ${msg['cost']:.4f}")

    # Chat input
    if prompt := st.chat_input("Ask the agent a question..."):
        # Add user message to history
        st.session_state["chat_history"].append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        # Call API
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                client = AgentAPIClient()
                try:
                    result = client.query(
                        query=prompt,
                        llm_provider=st.session_state.get("llm_provider", "claude"),
                        session_id=st.session_state.get("session_id"),
                    )

                    # Update session ID
                    st.session_state["session_id"] = result.get("session_id")

                    answer = result.get("final_answer", "No response")
                    st.markdown(answer)

                    # Store in history with metadata
                    st.session_state["chat_history"].append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "trace_id": result.get("trace_id", ""),
                            "tokens": result.get("total_tokens", 0),
                            "cost": result.get("cost_usd", 0.0),
                        }
                    )

                    # Show warnings
                    for warning in result.get("warnings", []):
                        st.warning(warning)

                except Exception as exc:
                    error_msg = f"Error: {exc}"
                    st.error(error_msg)
                    st.session_state["chat_history"].append(
                        {"role": "assistant", "content": error_msg}
                    )
