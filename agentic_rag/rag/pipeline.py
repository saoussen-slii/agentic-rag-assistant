"""RAG pipeline: answer a question from the user's documents.

The two steps of Retrieval-Augmented Generation:
1. Retrieval: find the chunks closest in meaning to the question.
2. Generation: give the question and those chunks to the LLM, which writes the answer.
"""

from dataclasses import dataclass, field

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel

from agentic_rag.rag.llm import get_llm
from agentic_rag.rag.prompts import NO_ANSWER, RAG_PROMPT, format_context
from agentic_rag.store.vector_store import search


@dataclass
class RagAnswer:
    """The answer to a question, with the passages it was written from."""

    text: str
    # (chunk, relevance score) pairs given to the LLM, best first.
    passages: list[tuple[Document, float]] = field(default_factory=list)


def answer_question(
    store: Chroma,
    question: str,
    llm: BaseChatModel | None = None,
    k: int | None = None,
) -> RagAnswer:
    """Answer a question using only the passages found in the vector store.

    Args:
        store: The session's vector store.
        question: The user's question.
        llm: Chat model that writes the answer. Defaults to the application model;
            tests pass a fake model instead.
        k: Number of passages to retrieve. Defaults to settings.top_k.

    Returns:
        The answer and the passages used. If no passage is found, the LLM is not
        called: there is nothing to answer from.
    """
    # 1. Retrieval
    passages = search(store, question, k=k)
    if not passages:
        return RagAnswer(text=NO_ANSWER)

    # 2. Generation: the prompt template feeds the LLM ("|" chains the two steps).
    chain = RAG_PROMPT | (llm or get_llm())
    chunks = [chunk for chunk, _ in passages]
    response = chain.invoke({"context": format_context(chunks), "question": question.strip()})
    return RagAnswer(text=response.content.strip(), passages=passages)
