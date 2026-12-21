"""Embedding model: turn a text into a vector of numbers that represents its meaning.

Two texts with a similar meaning get vectors that are close to each other, which
is what makes semantic search possible ("paid leave" finds "days off").

The model runs locally with sentence-transformers: it is free and needs no API
token. It is downloaded from the Hugging Face Hub the first time it is used, then
loaded from the local cache.
"""

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from agentic_rag.config import settings


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Return the embedding model, loaded only once per process.

    Loading the model takes a few seconds, so the same instance is reused
    for every call (lru_cache keeps the first result).
    """
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        # Unit-length vectors: closeness can then be measured with the cosine similarity.
        encode_kwargs={"normalize_embeddings": True},
    )
