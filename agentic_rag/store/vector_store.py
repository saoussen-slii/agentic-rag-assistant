"""Vector store: keep chunks and their embeddings, and find the closest ones to a question.

Each user session gets its own in-memory Chroma collection:
- users never see each other's documents, which matters on a public deployment;
- nothing is written to disk, so no document is kept after the session.

All in-memory collections of one process share the same Chroma storage, so each
collection gets a unique random name to stay separate from the others.
"""

import hashlib
import json
import uuid

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from agentic_rag.config import settings
from agentic_rag.store.embeddings import get_embeddings


def create_vector_store(embeddings: Embeddings | None = None) -> Chroma:
    """Create an empty, in-memory vector store for one user session.

    Args:
        embeddings: Embedding model to use. Defaults to the application model;
            tests pass a small fake model instead.
    """
    return Chroma(
        collection_name=f"session-{uuid.uuid4().hex}",
        embedding_function=embeddings or get_embeddings(),
        client=chromadb.EphemeralClient(),
        # Measure closeness with the cosine similarity (vectors are normalized).
        collection_configuration={"hnsw": {"space": "cosine"}},
        # Given explicitly, so LangChain does not read it from a deprecated Chroma setting.
        relevance_score_fn=cosine_similarity,
    )


def cosine_similarity(distance: float) -> float:
    """Turn a Chroma cosine distance into a relevance score between 0 and 1.

    The cosine distance goes from 0 (same meaning) to 2 (opposite meaning), so
    1 - distance goes from 1 to -1. Negative values mean "unrelated" and become 0.
    """
    return max(0.0, 1.0 - distance)


def delete_vector_store(store: Chroma) -> None:
    """Delete the collection and free its memory, e.g. when a session is reset."""
    store.delete_collection()


def chunk_id(chunk: Document) -> str:
    """Build a stable ID from a chunk's content and metadata.

    The same chunk always gets the same ID, so indexing a file twice does not
    create duplicates. If the file content changes, its chunks get new IDs.
    """
    key = json.dumps({"text": chunk.page_content, "metadata": chunk.metadata}, sort_keys=True)
    return hashlib.sha256(key.encode()).hexdigest()


def index_chunks(store: Chroma, chunks: list[Document]) -> int:
    """Add chunks to the store, skipping the ones already there.

    Embedding a chunk takes time, so only new chunks are embedded.

    Returns:
        The number of chunks actually added.
    """
    # A dict keyed by ID drops repeated chunks and keeps the original order.
    unique = {chunk_id(chunk): chunk for chunk in chunks}
    existing = set(store.get(ids=list(unique), include=[])["ids"]) if unique else set()

    new_ids = [id_ for id_ in unique if id_ not in existing]
    if new_ids:
        store.add_documents([unique[id_] for id_ in new_ids], ids=new_ids)
    return len(new_ids)


def remove_source(store: Chroma, source: str) -> int:
    """Remove every chunk of one file, e.g. when the user removes the upload.

    Returns:
        The number of chunks removed.
    """
    ids = store.get(where={"source": source}, include=[])["ids"]
    if ids:
        store.delete(ids=ids)
    return len(ids)


def search(store: Chroma, query: str, k: int | None = None) -> list[tuple[Document, float]]:
    """Find the chunks closest in meaning to a question.

    Args:
        store: The session's vector store.
        query: The user's question.
        k: Number of chunks to return. Defaults to settings.top_k.

    Returns:
        (chunk, score) pairs, best first. The score is a cosine similarity
        between 0 and 1: the higher, the closer the chunk is to the question.
        An empty list if the question is blank or the store is empty.
    """
    query = query.strip()
    if not query:
        return []
    return store.similarity_search_with_relevance_scores(query, k=k or settings.top_k)


def indexed_sources(store: Chroma) -> set[str]:
    """Return the names of the files that currently have chunks in the store."""
    metadatas = store.get(include=["metadatas"])["metadatas"]
    return {metadata["source"] for metadata in metadatas}
