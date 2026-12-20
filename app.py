"""Streamlit user interface: upload documents and ask questions about them.

Run locally with:
    streamlit run app.py
"""

import streamlit as st

# File types accepted by the uploader (without the leading dot).
SUPPORTED_FILE_TYPES = ["pdf", "txt", "csv", "xlsx"]

# Temporary answer, replaced by the RAG pipeline in a later step.
PLACEHOLDER_ANSWER = "I am still under construction. Soon I will answer from your documents."

st.set_page_config(page_title="Agentic RAG Assistant", page_icon=":material/description:")

# --- Session state ----------------------------------------------------------

# Streamlit reruns this whole script on every interaction, so normal variables
# are reset each time. The conversation is kept in st.session_state instead.
# Each message is a dict: {"role": "user" or "assistant", "content": text}.
st.session_state.setdefault("messages", [])


def clear_conversation() -> None:
    """Remove all messages. Runs before the next rerun, when the button is clicked."""
    st.session_state.messages = []


# --- Sidebar: documents -----------------------------------------------------

with st.sidebar:
    st.header("Documents")
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=SUPPORTED_FILE_TYPES,
        accept_multiple_files=True,
        help="Supported formats: PDF, TXT, CSV and Excel (.xlsx).",
    )

    if uploaded_files:
        st.caption(f"{len(uploaded_files)} file(s) uploaded:")
        for file in uploaded_files:
            st.markdown(f":material/description: {file.name}")
    else:
        st.caption("No documents uploaded yet.")

# --- Main area: chat --------------------------------------------------------

st.title("Agentic RAG Assistant")
st.caption("Upload your documents in the sidebar, then ask questions about their content.")

# Redraw the conversation so far.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle a new question.
if question := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    answer = PLACEHOLDER_ANSWER
    with st.chat_message("assistant"):
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})

# --- Sidebar: conversation controls -----------------------------------------

# Drawn last, so the button knows whether this run added the first message.
with st.sidebar:
    st.divider()
    st.button(
        "Clear conversation",
        icon=":material/delete_sweep:",
        width="stretch",
        on_click=clear_conversation,
        disabled=not st.session_state.messages,
    )
