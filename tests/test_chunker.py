"""Tests for the text chunker (agentic_rag/ingestion/chunker.py)."""

from langchain_core.documents import Document

from agentic_rag.ingestion.chunker import split_documents


def test_short_document_stays_in_one_chunk():
    document = Document(page_content="Short text.", metadata={"source": "a.txt"})

    chunks = split_documents([document], chunk_size=100, chunk_overlap=10)

    assert len(chunks) == 1
    assert chunks[0].page_content == "Short text."
    assert chunks[0].metadata == {"source": "a.txt", "start_index": 0, "chunk": 1}


def test_chunks_respect_the_maximum_size():
    document = Document(page_content="word " * 500, metadata={"source": "a.txt"})

    chunks = split_documents([document], chunk_size=100, chunk_overlap=20)

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 100 for chunk in chunks)


def test_consecutive_chunks_overlap():
    document = Document(page_content="word " * 60, metadata={"source": "a.txt"})

    first, second = split_documents([document], chunk_size=100, chunk_overlap=20)[:2]

    first_end = first.metadata["start_index"] + len(first.page_content)
    assert second.metadata["start_index"] < first_end


def test_start_index_points_to_the_chunk_in_the_original_text():
    text = "\n\n".join(f"Paragraph {i}. " + "Some policy text. " * 10 for i in range(5))
    document = Document(page_content=text, metadata={"source": "a.txt"})

    chunks = split_documents([document], chunk_size=200, chunk_overlap=20)

    for chunk in chunks:
        start = chunk.metadata["start_index"]
        assert text[start : start + len(chunk.page_content)] == chunk.page_content


def test_text_is_cut_between_paragraphs_first():
    paragraphs = ["A" * 60, "B" * 60, "C" * 60]
    document = Document(page_content="\n\n".join(paragraphs), metadata={"source": "a.txt"})

    chunks = split_documents([document], chunk_size=100, chunk_overlap=0)

    assert [chunk.page_content for chunk in chunks] == paragraphs


def test_metadata_is_kept_and_chunk_numbers_restart_per_document():
    documents = [
        Document(page_content="word " * 50, metadata={"source": "a.pdf", "page": 1}),
        Document(page_content="Row text.", metadata={"source": "b.xlsx", "sheet": "Q1", "row": 2}),
    ]

    chunks = split_documents(documents, chunk_size=100, chunk_overlap=10)

    pdf_chunks = [c for c in chunks if c.metadata["source"] == "a.pdf"]
    assert [c.metadata["chunk"] for c in pdf_chunks] == list(range(1, len(pdf_chunks) + 1))
    assert all(c.metadata["page"] == 1 for c in pdf_chunks)
    assert chunks[-1].metadata == {
        "source": "b.xlsx",
        "sheet": "Q1",
        "row": 2,
        "start_index": 0,
        "chunk": 1,
    }


def test_original_documents_are_not_modified():
    document = Document(page_content="word " * 50, metadata={"source": "a.txt"})

    split_documents([document], chunk_size=100, chunk_overlap=10)

    assert document.metadata == {"source": "a.txt"}
