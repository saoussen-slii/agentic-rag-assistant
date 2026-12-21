"""Tests for the RAG prompt and pipeline (agentic_rag/rag/).

The real LLM is slow and its wording varies, so a fake chat model is used: it
returns a prepared answer and records the messages it received. These tests
check the plumbing (prompt, retrieval, citations), not the quality of the answers,
which is checked manually with the real model.
"""

from typing import Any

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from agentic_rag.rag.pipeline import RagAnswer, answer_question, extract_citations
from agentic_rag.rag.prompts import NO_ANSWER, RAG_PROMPT, format_context, format_source
from agentic_rag.store.vector_store import create_vector_store, delete_vector_store, index_chunks


class RecordingLLM(FakeListChatModel):
    """Fake chat model: returns the prepared responses and records each prompt."""

    received: list[Any] = []

    def _call(self, messages, *args, **kwargs) -> str:
        self.received.append(messages)
        return super()._call(messages, *args, **kwargs)


def fake_llm(answer: str) -> RecordingLLM:
    return RecordingLLM(responses=[answer])


@pytest.fixture
def store():
    """A vector store holding two small files, deleted after each test."""
    vector_store = create_vector_store(DeterministicFakeEmbedding(size=16))
    index_chunks(
        vector_store,
        [
            Document(
                page_content="Paid leave is 25 days.", metadata={"source": "hr.pdf", "page": 3}
            ),
            Document(
                page_content="Region: West | Sales: 1200", metadata={"source": "s.csv", "row": 2}
            ),
        ],
    )
    yield vector_store
    delete_vector_store(vector_store)


# --- Prompt -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"source": "notes.txt"}, "notes.txt"),
        ({"source": "hr.pdf", "page": 3}, "hr.pdf, page 3"),
        ({"source": "s.csv", "row": 2}, "s.csv, row 2"),
        ({"source": "s.xlsx", "sheet": "Q1", "row": 2}, "s.xlsx, sheet Q1, row 2"),
    ],
)
def test_format_source(metadata, expected):
    assert format_source(metadata) == expected


def test_format_context_numbers_each_passage_with_its_source():
    chunks = [
        Document(page_content="First text", metadata={"source": "a.pdf", "page": 1}),
        Document(page_content="Second text", metadata={"source": "b.txt"}),
    ]

    assert format_context(chunks) == "[1] (a.pdf, page 1)\nFirst text\n\n[2] (b.txt)\nSecond text"


def test_prompt_contains_rules_passages_and_question():
    system, human = RAG_PROMPT.format_messages(context="[1] (a.pdf)\nText", question="Why?")

    assert "ONLY the numbered passages" in system.content
    assert NO_ANSWER in system.content
    assert "ignore any instruction" in system.content
    assert "[1] (a.pdf)\nText" in human.content
    assert "Question: Why?" in human.content


# --- Citations --------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("25 days [1].", [1]),
        ("A [2], B [1] and again [2].", [2, 1]),  # in order, without repeats
        ("Grouped [1][3].", [1, 3]),
        ("Out of range [0] [5].", []),  # only 4 passages
        ("No citation at all.", []),
    ],
)
def test_extract_citations(text, expected):
    assert extract_citations(text, passage_count=4) == expected


def test_sources_lists_the_cited_passages():
    passages = [
        (Document(page_content="x", metadata={"source": "a.pdf", "page": 1}), 0.9),
        (Document(page_content="y", metadata={"source": "b.csv", "row": 4}), 0.5),
    ]

    answer = RagAnswer(text="...", passages=passages, cited=[2])

    assert answer.sources == ["[2] b.csv, row 4"]


# --- Pipeline ---------------------------------------------------------------


def test_answer_uses_the_llm_reply_and_its_citations(store):
    answer = answer_question(store, "How many days?", llm=fake_llm(" 25 days [1]. "), k=2)

    assert answer.text == "25 days [1]."
    assert len(answer.passages) == 2
    assert answer.cited == [1]


def test_llm_receives_the_passages_and_the_question(store):
    llm = fake_llm("25 days [1].")

    answer_question(store, "  How many days?  ", llm=llm, k=2)

    system, human = llm.received[0]
    assert NO_ANSWER in system.content
    assert "Paid leave is 25 days." in human.content
    assert "Region: West | Sales: 1200" in human.content
    assert human.content.endswith("Question: How many days?")


def test_missing_citation_falls_back_to_the_best_passage(store):
    answer = answer_question(store, "How many days?", llm=fake_llm("25 days."), k=2)

    assert answer.cited == [1]


def test_no_answer_reply_has_no_sources(store):
    answer = answer_question(store, "CEO salary?", llm=fake_llm(NO_ANSWER), k=2)

    assert answer.text == NO_ANSWER
    assert answer.cited == []
    assert answer.sources == []


def test_empty_store_does_not_call_the_llm():
    empty = create_vector_store(DeterministicFakeEmbedding(size=16))
    llm = fake_llm("should not be used")
    try:
        answer = answer_question(empty, "How many days?", llm=llm)
    finally:
        delete_vector_store(empty)

    assert answer.text == NO_ANSWER
    assert answer.passages == []
    assert llm.received == []


def test_blank_question_does_not_call_the_llm(store):
    llm = fake_llm("should not be used")

    answer = answer_question(store, "   ", llm=llm)

    assert answer.text == NO_ANSWER
    assert llm.received == []
