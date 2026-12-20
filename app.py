"""Streamlit user interface: upload documents and ask questions about them.

Run locally with:
    streamlit run app.py
"""

import streamlit as st

# File types accepted by the uploader (without the leading dot).
SUPPORTED_FILE_TYPES = ["pdf", "txt", "csv", "xlsx"]

st.set_page_config(page_title="Agentic RAG Assistant", page_icon="📄")

st.title("Agentic RAG Assistant")
st.caption("Upload your documents, then ask questions about their content.")

# --- Document upload --------------------------------------------------------

uploaded_files = st.file_uploader(
    "Upload documents",
    type=SUPPORTED_FILE_TYPES,
    accept_multiple_files=True,
    help="Supported formats: PDF, TXT, CSV and Excel (.xlsx).",
)

if uploaded_files:
    st.write(f"{len(uploaded_files)} file(s) uploaded.")

# --- Question input ---------------------------------------------------------

question = st.chat_input("Ask a question about your documents")

if question:
    with st.chat_message("user"):
        st.write(question)
