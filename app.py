"""Streamlit user interface: upload documents and ask questions about them.

Run locally with:
    streamlit run app.py
"""

import hashlib
import logging
import time

import pandas as pd
import streamlit as st
from langchain_chroma import Chroma
from langchain_core.documents import Document

from agentic_rag.agents.workflow import run_workflow
from agentic_rag.config import settings
from agentic_rag.guardrails.errors import friendly_error
from agentic_rag.guardrails.pii import mask_pii
from agentic_rag.guardrails.questions import QuestionValidationError, validate_question
from agentic_rag.guardrails.safety import (
    UnsafeContentError,
    check_answer,
    check_question,
    get_classifier,
)
from agentic_rag.guardrails.uploads import (
    UploadValidationError,
    check_file_count,
    check_file_size,
    check_tables,
)
from agentic_rag.ingestion.chunker import split_documents
from agentic_rag.ingestion.loaders import (
    SUPPORTED_EXTENSIONS,
    DocumentLoadError,
    load_document,
    load_tables,
)
from agentic_rag.logging_config import setup_logging
from agentic_rag.rag.llm import get_llm
from agentic_rag.rag.prompts import format_source
from agentic_rag.store.vector_store import create_vector_store, index_chunks, remove_source

setup_logging()
logger = logging.getLogger("agentic_rag.app")

st.set_page_config(page_title="Agentic RAG Assistant", page_icon=":material/description:")

# --- Session state ----------------------------------------------------------

# Streamlit reruns this whole script on every interaction, so normal variables
# are reset each time. Values that must survive reruns live in st.session_state.
# messages: the conversation, each message is {"role": ..., "content": text}.
# Assistant messages also have "sources" (the passages the answer was written from)
# and "steps" (what each agent did). Answers written from the documents also keep
# "question": the complete question they answer, used to understand follow-ups.
st.session_state.setdefault("messages", [])
# indexed_files: name -> content fingerprint of each file in the vector store.
st.session_state.setdefault("indexed_files", {})
# tables: file name -> {table name: table}, for the agents' table statistics tool.
st.session_state.setdefault("tables", {})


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
def ingest_file(
    data: bytes, filename: str
) -> tuple[list[Document], list[Document], dict[str, pd.DataFrame]]:
    """Load a file, split it into chunks and read its tables (CSV and Excel).

    Cached: Streamlit reruns the script on every interaction, but a file with the
    same name and content is only processed once.

    Returns:
        The loaded documents (pages, rows...), their chunks and the file's tables.
    """
    documents = load_document(data, filename)
    return documents, split_documents(documents), load_tables(data, filename)


def sync_file(
    name: str, data: bytes, chunks: list[Document], tables: dict[str, pd.DataFrame]
) -> None:
    """Make sure the vector store holds the current version of a file.

    New file: its chunks are indexed. Same file again: nothing to do.
    Same name with new content: the old chunks are replaced.
    """
    fingerprint = hashlib.sha256(data).hexdigest()
    if st.session_state.indexed_files.get(name) == fingerprint:
        return
    store = get_vector_store()
    remove_source(store, name)
    start = time.perf_counter()
    with st.spinner(f"Indexing {name}..."):
        index_chunks(store, chunks)
    logger.info("Indexed %s: %d chunk(s) in %.1f s", name, len(chunks), time.perf_counter() - start)
    st.session_state.indexed_files[name] = fingerprint
    st.session_state.tables[name] = tables


def remove_missing_files(current_names: set[str]) -> None:
    """Remove from the vector store the files the user removed from the uploader."""
    for name in list(st.session_state.indexed_files):
        if name not in current_names:
            remove_source(get_vector_store(), name)
            logger.info("Removed %s from the search", name)
            del st.session_state.indexed_files[name]
            st.session_state.tables.pop(name, None)


def describe_parts(documents: list[Document]) -> str:
    """Describe what a file was split into: pages, rows or a single text."""
    count = len(documents)
    if "page" in documents[0].metadata:
        return f"{count} page(s)"
    if "row" in documents[0].metadata:
        return f"{count} row(s)"
    return "1 text"


# --- Answers ----------------------------------------------------------------


def conversation_history() -> list[tuple[str, str]]:
    """The previous (question, answer) pairs answered from the documents, oldest first.

    Refusals, errors and greetings are left out: they say nothing about the
    documents. Each question is the complete one the agents answered, so a chain
    of follow-ups ("And in 2023?", then "And in 2022?") stays understandable.
    """
    return [
        (message["question"], message["content"])
        for message in st.session_state.messages
        if message.get("question")
    ]


def generate_answer(question: str) -> dict:
    """Answer a question with the agent workflow.

    Returns:
        An assistant message: {"role", "content", "sources", "steps"}. Each source
        is a dict with the passage number, location, text and score, so the
        message can be redrawn after a rerun.
    """
    if not st.session_state.indexed_files:
        return {
            "role": "assistant",
            "content": "Please upload at least one document in the sidebar first.",
            "sources": [],
            "steps": [],
        }

    start = time.perf_counter()
    # The model is loaded once for the whole application (about 15 s the first time).
    with st.spinner("Loading the language model (first question only)..."):
        llm = get_llm()
    # All the tables of all the files, e.g. {"sales.csv": ..., "book.xlsx, sheet Q1": ...}.
    tables = {
        name: table
        for file_tables in st.session_state.tables.values()
        for name, table in file_tables.items()
    }
    with st.spinner("The agents are planning, searching and writing the answer..."):
        state = run_workflow(
            get_vector_store(),
            question,
            llm=llm,
            tables=tables,
            history=conversation_history(),
        )
    result = state["answer"]
    steps = state["steps"]

    # The documents may contain offensive content that the answer repeats.
    try:
        check_answer(result.text)
    except UnsafeContentError as error:
        logger.warning("Answer withheld: %s", error.category)
        steps = [*steps, "Guardrails: answer withheld (offensive content)."]
        return {"role": "assistant", "content": str(error), "sources": [], "steps": steps}

    # Personal details are hidden in the answer and in the passages shown.
    text, hidden = mask_pii(result.text)
    if hidden:
        steps = [*steps, f"Guardrails: hid {hidden} personal detail(s)."]

    sources = [
        {
            "number": number,
            "location": format_source(result.passages[number - 1][0].metadata),
            "text": mask_pii(result.passages[number - 1][0].page_content)[0],
            "score": result.passages[number - 1][1],
            "computed": "tool" in result.passages[number - 1][0].metadata,
        }
        for number in result.cited
    ]
    # Only metadata is logged, never the question or the answer (privacy).
    logger.info(
        "Answered in %.1f s (route=%s, rewritten=%s, passages=%d, cited=%d, retries=%d, hidden=%d)",
        time.perf_counter() - start,
        state.get("route"),
        state["question"] != question,
        len(result.passages),
        len(result.cited),
        state.get("retries", 0),
        hidden,
    )
    answer = {"role": "assistant", "content": text, "sources": sources, "steps": steps}
    if state.get("route") == "documents":
        answer["question"] = state["question"]
    return answer


def show_sources(sources: list[dict]) -> None:
    """Show the passages an answer relies on, under the answer."""
    if not sources:
        return
    locations = " · ".join(f"[{s['number']}] {s['location']}" for s in sources)
    st.caption(f":material/description: Sources: {locations}")
    # The exact passages, hidden by default: lets the user check the answer.
    with st.expander("Show passages", icon=":material/format_quote:"):
        for source in sources:
            st.markdown(f"**[{source['number']}] {source['location']}**")
            if source.get("computed"):
                st.caption("Computed exactly with pandas")
            else:
                st.caption(f"Relevance {source['score']:.2f}")
            st.text(source["text"])


def show_steps(steps: list[str]) -> None:
    """Show what each agent did, so the user can follow the reasoning."""
    if not steps:
        return
    with st.expander("How I answered", icon=":material/account_tree:"):
        for number, step in enumerate(steps, start=1):
            st.caption(f"{number}. {step}")


# --- Sidebar: documents -----------------------------------------------------

with st.sidebar:
    st.header("Documents")
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=SUPPORTED_EXTENSIONS,
        accept_multiple_files=True,
        help=(
            "Supported formats: PDF, TXT, CSV and Excel (.xlsx). "
            f"Up to {settings.max_files} files of {settings.max_file_size_mb} MB each, "
            f"and {settings.max_table_rows:,} rows per table."
        ),
    )

    files = uploaded_files or []
    try:
        check_file_count(len(files))
    except UploadValidationError as error:
        st.warning(str(error), icon=":material/warning:")
        files = files[: settings.max_files]

    # Technical details per file, shown in the "Details" panel.
    details: list[str] = []
    ready_names: set[str] = set()

    for file in files:
        try:
            # Checked before reading, so a huge file is never parsed.
            check_file_size(file.size, file.name)
            data = file.getvalue()
            documents, file_chunks, file_tables = ingest_file(data, file.name)
            # Checked before indexing, the slow step (one embedding per row).
            check_tables(file_tables)
            sync_file(file.name, data, file_chunks, file_tables)
        except (DocumentLoadError, UploadValidationError) as error:
            # Expected problem: the message already says what is wrong with the file.
            logger.info("File rejected: %s", error)
            st.error(str(error), icon=":material/error:")
            continue
        except Exception as error:
            # Unexpected problem (a bug, a model that cannot load...): logged in full,
            # the user gets a short message. The other files are still processed.
            st.error(friendly_error(error, f"reading {file.name}"), icon=":material/error:")
            continue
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

# The title stays at the top of the page while the conversation scrolls.
# Streamlit has no setting for this, so a small CSS rule makes it "sticky". It
# uses the .st-key-page_header class that Streamlit adds to the container with
# key="page_header" (the documented way to style one element):
# - Streamlit wraps the container in a block of its own size, so the rule goes on
#   that wrapper (the element that directly contains the container);
# - top: 3.75rem keeps it just below Streamlit's toolbar (3.75rem high);
# - the page starts 2.25rem below the toolbar, so the title would slide up by that
#   much before sticking: the block starts 2.25rem higher (negative margin) and pads
#   the title back down, so it stays at the same place from the first scroll;
# - each block around the title takes the page background (inherit), in light
#   and dark mode, so the messages scrolling under the title are hidden.
st.html(
    """
    <style>
    body :has(.st-key-page_header) {
        background-color: inherit;
    }
    :has(> .st-key-page_header) {
        position: sticky;
        top: 3.75rem;
        z-index: 100;
        margin-top: -2.25rem;
        padding-top: 2.25rem;
        padding-bottom: 0.5rem;
    }
    </style>
    """
)
with st.container(key="page_header"):
    st.title("Agentic RAG Assistant")
    st.caption("Upload your documents in the sidebar, then ask questions about their content.")

# Redraw the conversation so far.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources", []))
        show_steps(message.get("steps", []))

# Handle a new question.
# max_chars stops the user typing more; validate_question() checks it again on the server.
if question := st.chat_input(
    "Ask a question about your documents", max_chars=settings.max_question_chars
):
    # Personal details typed by the user are hidden too: they are not needed to search
    # the documents, and must not be kept in the history (or, later, in the logs).
    shown_question, _ = mask_pii(question)
    st.session_state.messages.append({"role": "user", "content": shown_question})
    with st.chat_message("user"):
        st.markdown(shown_question)

    with st.chat_message("assistant"):
        try:
            # The agents receive the cleaned and masked question, never the raw text.
            cleaned, _ = mask_pii(validate_question(question))
            with st.spinner("Loading the safety model (first question only)..."):
                get_classifier()
            check_question(cleaned)
            answer = generate_answer(cleaned)
        except (QuestionValidationError, UnsafeContentError) as error:
            # A rejected question gets a short reply instead of an answer.
            logger.info("Question rejected: %s", getattr(error, "category", type(error).__name__))
            answer = {"role": "assistant", "content": str(error), "sources": [], "steps": []}
        except Exception as error:
            # Unexpected problem: logged in full, the conversation goes on.
            message = friendly_error(error, "answering your question")
            answer = {"role": "assistant", "content": message, "sources": [], "steps": []}
        st.markdown(answer["content"])
        show_sources(answer["sources"])
        show_steps(answer["steps"])
    st.session_state.messages.append(answer)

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
