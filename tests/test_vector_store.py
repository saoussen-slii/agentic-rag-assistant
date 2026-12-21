"""Tests for the vector store (agentic_rag/store/vector_store.py).

A fake embedding model is used: it is instant and needs no download. It gives
the same vector to the same text, so a question identical to a chunk finds it
first; it does not capture meaning, which is checked manually with the real model.
"""

import chromadb
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from agentic_rag.config import settings
from agentic_rag.store.vector_store import (
    chunk_id,
    cosine_similarity,
    create_vector_store,
    delete_vector_store,
    index_chunks,
    indexed_sources,
    remove_source,
    search,
)


@pytest.fixture
def store():
    """An empty vector store with a fake embedding model, deleted after each test."""
    vector_store = create_vector_store(DeterministicFakeEmbedding(size=16))
    yield vector_store
    delete_vector_store(vector_store)


def make_chunk(text: str, source: str = "hr.pdf", **metadata) -> Document:
    return Document(page_content=text, metadata={"source": source, **metadata})


def count(store) -> int:
    return len(store.get(include=[])["ids"])


# --- Creation and deletion --------------------------------------------------


def test_new_store_is_empty(store):
    assert count(store) == 0


def test_each_session_gets_its_own_collection():
    fake = DeterministicFakeEmbedding(size=16)
    alice, bob = create_vector_store(fake), create_vector_store(fake)
    try:
        index_chunks(alice, [make_chunk("Alice's private document")])

        assert count(alice) == 1
        assert count(bob) == 0
    finally:
        delete_vector_store(alice)
        delete_vector_store(bob)


def test_delete_removes_the_collection():
    vector_store = create_vector_store(DeterministicFakeEmbedding(size=16))
    name = vector_store._collection.name

    delete_vector_store(vector_store)

    names = [collection.name for collection in chromadb.EphemeralClient().list_collections()]
    assert name not in names


# --- Chunk IDs --------------------------------------------------------------


def test_same_chunk_gets_the_same_id():
    assert chunk_id(make_chunk("Rule 1", page=1)) == chunk_id(make_chunk("Rule 1", page=1))


def test_different_text_or_metadata_gets_a_different_id():
    original = chunk_id(make_chunk("Rule 1", page=1))

    assert chunk_id(make_chunk("Rule 1 updated", page=1)) != original
    assert chunk_id(make_chunk("Rule 1", page=2)) != original


# --- Indexing ---------------------------------------------------------------


def test_index_adds_new_chunks(store):
    added = index_chunks(store, [make_chunk("Rule 1"), make_chunk("Rule 2")])

    assert added == 2
    assert count(store) == 2


def test_indexing_the_same_chunks_twice_adds_nothing(store):
    chunks = [make_chunk("Rule 1"), make_chunk("Rule 2")]
    index_chunks(store, chunks)

    assert index_chunks(store, chunks) == 0
    assert count(store) == 2


def test_repeated_chunk_in_one_call_is_added_once(store):
    assert index_chunks(store, [make_chunk("Rule 1"), make_chunk("Rule 1")]) == 1


def test_indexing_an_empty_list_does_nothing(store):
    assert index_chunks(store, []) == 0


# --- Removing a file --------------------------------------------------------


def test_remove_source_removes_only_that_file(store):
    index_chunks(
        store,
        [
            make_chunk("HR rule 1", source="hr.pdf"),
            make_chunk("HR rule 2", source="hr.pdf"),
            make_chunk("Region: West", source="sales.csv"),
        ],
    )

    removed = remove_source(store, "hr.pdf")

    assert removed == 2
    assert indexed_sources(store) == {"sales.csv"}


def test_removing_an_unknown_file_does_nothing(store):
    index_chunks(store, [make_chunk("Rule 1")])

    assert remove_source(store, "unknown.pdf") == 0
    assert count(store) == 1


def test_indexed_sources_lists_each_file_once(store):
    index_chunks(
        store,
        [
            make_chunk("A", source="a.pdf"),
            make_chunk("B", source="a.pdf"),
            make_chunk("C", "b.csv"),
        ],
    )

    assert indexed_sources(store) == {"a.pdf", "b.csv"}


# --- Search -----------------------------------------------------------------


def test_search_finds_the_matching_chunk_first(store):
    index_chunks(store, [make_chunk(f"Rule number {i}") for i in range(10)])

    results = search(store, "Rule number 7", k=3)

    best_chunk, best_score = results[0]
    assert best_chunk.page_content == "Rule number 7"
    assert best_score == pytest.approx(1.0)


def test_search_scores_are_sorted_best_first(store):
    index_chunks(store, [make_chunk(f"Rule number {i}") for i in range(10)])

    scores = [score for _, score in search(store, "Rule number 3", k=5)]

    assert scores == sorted(scores, reverse=True)


def test_search_keeps_the_chunk_metadata(store):
    index_chunks(store, [make_chunk("Paid leave is 25 days.", source="hr.pdf", page=3)])

    chunk, _ = search(store, "Paid leave is 25 days.", k=1)[0]

    assert chunk.metadata == {"source": "hr.pdf", "page": 3}


def test_search_returns_top_k_by_default(store):
    index_chunks(store, [make_chunk(f"Rule number {i}") for i in range(settings.top_k + 3)])

    assert len(search(store, "Rule number 1")) == settings.top_k


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_blank_question_returns_nothing(store, query):
    index_chunks(store, [make_chunk("Rule 1")])

    assert search(store, query) == []


def test_search_in_an_empty_store_returns_nothing(store):
    assert search(store, "Any question") == []


@pytest.mark.parametrize(
    ("distance", "score"),
    [(0.0, 1.0), (0.25, 0.75), (1.0, 0.0), (1.6, 0.0), (2.0, 0.0)],
)
def test_relevance_score_stays_between_0_and_1(distance, score):
    assert cosine_similarity(distance) == pytest.approx(score)
