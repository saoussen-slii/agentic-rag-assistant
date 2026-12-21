"""Streamlit user interface: upload documents and ask questions about them.

Run locally with:
    streamlit run app.py
"""

import hashlib

import streamlit as st
from langchain_chroma import Chroma
from langchain_core.documents import Document

from agentic_rag.ingestion.chunker import split_documents
from agentic_rag.ingestion.loaders import SUPPORTED_EXTENSIONS, DocumentLoadError, load_document
from agentic_rag.store.vector_store import create_vector_store, index_chunks, remove_source, search

st.set_page_config(page_title="Agentic RAG Assistant", page_icon=":material/description:")

# --- Session state ----------------------------------------------------------

# Streamlit reruns this whole script on every interaction, so normal variables
# are reset each time. Values that must survive reruns live in st.session_state.
# messages: the conversation, each message is {"role": ..., "content": text}.
st.session_state.setdefault("messages", [])
# indexed_files: name -> content fingerprint of each file in the vector store.
st.session_state.setdefault("indexed_files", {})


def clear_conversation() -> None:
    """Remove all messages. Runs before the next rerun, when the button is clicked."""
    st.session_state.messages = []


def get_vector_store() -> Chroma:
    """Return this session's vector store, created on first use."""
    if "vector_store" not in st.session_state:
        with st.spinner("Loading the search model..."):
            st.session_state.vector_store = create_vector_store()
    return st.session_state.vector_store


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


def sync_file(name: str, data: bytes, chunks: list[Document]) -> None:
    """Make sure the vector store holds the current version of a file.

    New file: its chunks are indexed. Same file again: nothing to do.
    Same name with new content: the old chunks are replaced.
    """
    fingerprint = hashlib.sha256(data).hexdigest()
    if st.session_state.indexed_files.get(name) == fingerprint:
        return
    store = get_vector_store()
    remove_source(store, name)
    with st.spinner(f"Indexing {name}..."):
        index_chunks(store, chunks)
    st.session_state.indexed_files[name] = fingerprint


def remove_missing_files(current_names: set[str]) -> None:
    """Remove from the vector store the files the user removed from the uploader."""
    for name in list(st.session_state.indexed_files):
        if name not in current_names:
            remove_source(get_vector_store(), name)
            del st.session_state.indexed_files[name]


def describe_parts(documents: list[Document]) -> str:
    """Describe what a file was split into: pages, rows or a single text."""
    count = len(documents)
    if "page" in documents[0].metadata:
        return f"{count} page(s)"
    if "row" in documents[0].metadata:
        return f"{count} row(s)"
    return "1 text"


# --- Search results ---------------------------------------------------------


def format_source(metadata: dict) -> str:
    """Readable location of a chunk, e.g. "hr.pdf, page 3" or "sales.xlsx, sheet Q1, row 2"."""
    parts = [metadata["source"]]
    if "page" in metadata:
        parts.append(f"page {metadata['page']}")
    if "sheet" in metadata:
        parts.append(f"sheet {metadata['sheet']}")
    if "row" in metadata:
        parts.append(f"row {metadata['row']}")
    return ", ".join(parts)


def answer_with_passages(question: str) -> str:
    """Temporary answer: show the most relevant passages found in the documents.

    The LLM will turn these passages into a written answer in the next step.
    """
    if not st.session_state.indexed_files:
        return "Please upload at least one document in the sidebar first."

    results = search(get_vector_store(), question)
    if not results:
        return "I could not find any relevant passage in your documents."

    lines = ["Here are the most relevant passages from your documents:"]
    for chunk, score in results:
        quote = chunk.page_content.replace("\n", "\n> ")
        lines.append(
            f"> {quote}\n\n:material/description: *{format_source(chunk.metadata)}* "
            f"· relevance {score:.2f}"
        )
    return "\n\n".join(lines)


# --- Sidebar: documents -----------------------------------------------------

with st.sidebar:
    st.header("Documents")
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=SUPPORTED_EXTENSIONS,
        accept_multiple_files=True,
        help="Supported formats: PDF, TXT, CSV and Excel (.xlsx).",
    )

    # Technical details per file, shown in the "Details" panel.
    details: list[str] = []
    ready_names: set[str] = set()

    for file in uploaded_files or []:
        data = file.getvalue()
        try:
            documents, file_chunks = ingest_file(data, file.name)
        except DocumentLoadError as error:
            st.error(str(error), icon=":material/error:")
            continue
        sync_file(file.name, data, file_chunks)
        ready_names.add(file.name)
        details.append(f"{file.name}: {len(file_chunks)} chunk(s)")
        st.markdown(
            f":material/description: **{file.name}**  \n"
            f":green[:material/check_circle:] Ready · {describe_parts(documents)}"
        )

    # Files removed from the uploader (or now unreadable) leave the search.
    remove_missing_files(ready_names)

    if details:
        # Hidden by default: useful for debugging and demos, not for end users.
        with st.expander("Details", icon=":material/info:"):
            for line in details:
                st.caption(line)
            total = len(get_vector_store().get(include=[])["ids"])
            st.caption(f"Total: {total} chunk(s) indexed for search.")
    elif not uploaded_files:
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

    with st.chat_message("assistant"):
        with st.spinner("Searching your documents..."):
            answer = answer_with_passages(question)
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
