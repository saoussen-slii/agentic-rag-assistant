"""RAG pipeline: answer a question from the user's documents.

The two steps of Retrieval-Augmented Generation:
1. Retrieval: find the chunks closest in meaning to the question.
2. Generation: give the question and those chunks to the LLM, which writes the answer.
"""

import re
from dataclasses import dataclass, field

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel

from agentic_rag.rag.llm import get_llm
from agentic_rag.rag.prompts import NO_ANSWER, RAG_PROMPT, format_context, format_source
from agentic_rag.store.vector_store import search

# A citation in the answer: a passage number in square brackets, e.g. [2].
CITATION_PATTERN = re.compile(r"\[(\d+)\]")


@dataclass
class RagAnswer:
    """The answer to a question, with the passages it was written from."""

    text: str
    # (chunk, relevance score) pairs given to the LLM, best first.
    passages: list[tuple[Document, float]] = field(default_factory=list)
    # Numbers of the passages the answer relies on (1 = first passage).
    cited: list[int] = field(default_factory=list)

    @property
    def sources(self) -> list[str]:
        """Readable locations of the cited passages, e.g. "[1] hr.pdf, page 3"."""
        return [
            f"[{number}] {format_source(self.passages[number - 1][0].metadata)}"
            for number in self.cited
        ]


def extract_citations(text: str, passage_count: int) -> list[int]:
    """Return the passage numbers cited in the answer, in order, without repeats.

    Numbers that do not match a passage (e.g. [7] with 4 passages) are ignored:
    the model may write them by mistake.
    """
    numbers = (int(match) for match in CITATION_PATTERN.findall(text))
    return list(dict.fromkeys(n for n in numbers if 1 <= n <= passage_count))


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
        The answer, the passages used and the cited passage numbers. If no passage
        is found, the LLM is not called: there is nothing to answer from.
    """
    # 1. Retrieval
    passages = search(store, question, k=k)
    # 2. Generation
    return write_answer(question, passages, llm)


def write_answer(
    question: str,
    passages: list[tuple[Document, float]],
    llm: BaseChatModel | None = None,
) -> RagAnswer:
    """Write an answer from passages that were already retrieved.

    Used by answer_question() and by the writer agent.

    Returns:
        The answer and its citations. If there is no passage, the LLM is not
        called: there is nothing to answer from.
    """
    if not passages:
        return RagAnswer(text=NO_ANSWER)

    # The prompt template feeds the LLM ("|" chains the two steps).
    chain = RAG_PROMPT | (llm or get_llm())
    chunks = [chunk for chunk, _ in passages]
    response = chain.invoke({"context": format_context(chunks), "question": question.strip()})
    text = response.content.strip()

    # Citations
    if NO_ANSWER in text:
        cited = []  # Nothing was found, so there is no source to show.
    else:
        # A small model sometimes forgets to cite: fall back to the best passage.
        cited = extract_citations(text, len(passages)) or [1]
    return RagAnswer(text=text, passages=passages, cited=cited)
