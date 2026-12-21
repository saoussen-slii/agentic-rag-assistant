"""Vector store: keep chunks and their embeddings, and find the closest ones to a question.

Each user session gets its own in-memory Chroma collection:
- users never see each other's documents, which matters on a public deployment;
- nothing is written to disk, so no document is kept after the session.

All in-memory collections of one process share the same Chroma storage, so each
collection gets a unique random name to stay separate from the others.
"""

import uuid

import chromadb
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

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
    )


def delete_vector_store(store: Chroma) -> None:
    """Delete the collection and free its memory, e.g. when a session is reset."""
    store.delete_collection()
