"""Streamlit user interface: upload documents and ask questions about them.

Run locally with:
    streamlit run app.py
"""

import streamlit as st
from langchain_core.documents import Document

from agentic_rag.ingestion.chunker import split_documents
from agentic_rag.ingestion.loaders import SUPPORTED_EXTENSIONS, DocumentLoadError, load_document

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


# --- Document processing ----------------------------------------------------


@st.cache_data(max_entries=100, show_spinner="Reading document...")
def ingest_file(data: bytes, filename: str) -> tuple[list[Document], list[Document]]:
    """Load a file and split it into chunks.

    Cached: Streamlit reruns the script on every interaction, but a file with the
    same name and content is only processed once.

    Returns:
        The loaded documents (pages, rows...) and their chunks.
    """
    documents = load_document(data, filename)
    return documents, split_documents(documents)


def describe_parts(documents: list[Document]) -> str:
    """Describe what a file was split into: pages, rows or a single text."""
    count = len(documents)
    if "page" in documents[0].metadata:
        return f"{count} page(s)"
    if "row" in documents[0].metadata:
        return f"{count} row(s)"
    return "1 text"


# --- Sidebar: documents -----------------------------------------------------

with st.sidebar:
    st.header("Documents")
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=SUPPORTED_EXTENSIONS,
        accept_multiple_files=True,
        help="Supported formats: PDF, TXT, CSV and Excel (.xlsx).",
    )

    # All chunks of the readable files; used by the search in the next steps.
    chunks: list[Document] = []
    # Technical details per file, shown in the "Details" panel.
    details: list[str] = []

    if uploaded_files:
        for file in uploaded_files:
            try:
                documents, file_chunks = ingest_file(file.getvalue(), file.name)
            except DocumentLoadError as error:
                st.error(str(error), icon=":material/error:")
                continue
            chunks.extend(file_chunks)
            details.append(f"{file.name}: {len(file_chunks)} chunk(s)")
            st.markdown(
                f":material/description: **{file.name}**  \n"
                f":green[:material/check_circle:] Ready · {describe_parts(documents)}"
            )

        if details:
            # Hidden by default: useful for debugging and demos, not for end users.
            with st.expander("Details", icon=":material/info:"):
                for line in details:
                    st.caption(line)
                st.caption(f"Total: {len(chunks)} chunk(s) ready for search.")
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
