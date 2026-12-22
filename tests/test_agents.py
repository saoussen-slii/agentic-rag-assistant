"""Tests for the agents (agentic_rag/agents/).

A fake chat model replays prepared replies in order: first the planner's route
(CHAT or DOCUMENTS), then the writer's answer(s). This makes every path of the
workflow testable without the real, slow LLM.
"""

import pandas as pd
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from agentic_rag.agents.planner import CHAT_REPLY, plan
from agentic_rag.agents.rewriter import (
    MAX_ANSWER_CHARS,
    clean_rewrite,
    format_conversation,
    looks_like_follow_up,
    rewrite_question,
)
from agentic_rag.agents.tools import is_label_column, needs_table_tool, table_statistics
from agentic_rag.agents.validator import (
    MAX_RETRIES,
    NUMBERS_WARNING,
    unsupported_numbers,
    validate,
)
from agentic_rag.agents.workflow import run_workflow
from agentic_rag.rag.pipeline import RagAnswer
from agentic_rag.rag.prompts import NO_ANSWER
from agentic_rag.store.vector_store import create_vector_store, delete_vector_store, index_chunks

SALES = pd.DataFrame(
    {
        "Region": ["West", "East", "North", "East"],
        "Year": [2024, 2024, 2024, 2023],
        "Sales": [1200, 950, 700, 1300],
    }
)


def fake_llm(*replies: str) -> FakeListChatModel:
    return FakeListChatModel(responses=list(replies))


@pytest.fixture
def store():
    """A vector store with one HR passage, deleted after each test."""
    vector_store = create_vector_store(DeterministicFakeEmbedding(size=16))
    index_chunks(
        vector_store,
        [Document(page_content="Paid leave is 25 days.", metadata={"source": "hr.pdf"})],
    )
    yield vector_store
    delete_vector_store(vector_store)


# --- Planner ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "route"),
    [
        ("CHAT", "chat"),
        ("chat.", "chat"),
        ("DOCUMENTS", "documents"),
        ("I am not sure", "documents"),  # unclear reply: search, to be safe
    ],
)
def test_plan_reads_the_llm_reply(reply, route):
    assert plan("Hello", llm=fake_llm(reply)) == route


# --- Table tool -------------------------------------------------------------


def test_table_statistics_are_exact():
    stats = table_statistics("sales.csv", SALES)

    assert "Table sales.csv: 4 rows. Columns: Region, Year, Sales." in stats
    assert "Sales: total 4150, average 1037.50" in stats
    assert "highest 1300 (Region: East, Year: 2023)" in stats
    assert "lowest 700 (Region: North, Year: 2024)" in stats
    assert "Total Sales by Region: East 2250, West 1200, North 700." in stats


def test_label_columns_like_years_are_not_added_up():
    assert "Year: total" not in table_statistics("sales.csv", SALES)


@pytest.mark.parametrize(
    "column",
    ["Year", "Date", "Customer ID", "customer_id", "OrderID", "Invoice number", "Order No"],
)
def test_label_columns_are_detected(column):
    assert is_label_column(column)


@pytest.mark.parametrize(
    "column",
    ["Sales", "Paid_amount", "Valid_units", "Width", "Number of employees", "No. of staff"],
)
def test_quantities_are_not_label_columns(column):
    # "Paid", "Valid" and "Width" contain "id"; "number of" is a count.
    assert not is_label_column(column)


def test_quantity_containing_id_is_added_up():
    table = pd.DataFrame({"Region": ["West", "East"], "Paid_amount": [100, 250]})

    assert "Paid_amount: total 350" in table_statistics("pay.csv", table)


def test_no_group_totals_when_each_group_has_one_row():
    table = pd.DataFrame({"Region": ["West", "East"], "Sales": [1, 2]})

    assert "by Region" not in table_statistics("t.csv", table)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Which region had the highest sales?", True),  # calculation word
        ("What is the total?", True),
        ("Show me the Sales of the East", True),  # column name
        ("How many days off do I get?", False),
    ],
)
def test_needs_table_tool(question, expected):
    assert needs_table_tool(question, {"sales.csv": SALES}) is expected


def test_table_tool_is_not_needed_without_tables():
    assert needs_table_tool("Which is the highest?", {}) is False


# --- Validator --------------------------------------------------------------


PASSAGES = [(Document(page_content="Total 6150, average 1025.00, highest 1,300 in 2023."), 1.0)]


@pytest.mark.parametrize(
    ("answer", "unsupported"),
    [
        ("The total is 6,150 [1].", []),  # same value, other format
        ("Average 1025 and highest 1300.", []),
        ("It was 7000 in 2024 [2].", ["7000", "2024"]),  # [2] is a citation, ignored
        ("No numbers here.", []),
    ],
)
def test_unsupported_numbers(answer, unsupported):
    assert unsupported_numbers(answer, PASSAGES) == unsupported


def test_validate_verdicts():
    assert validate(RagAnswer("Total 6150.", PASSAGES), retries=0) == "valid"
    assert validate(RagAnswer("Total 9999.", PASSAGES), retries=0) == "flagged"
    assert validate(RagAnswer(NO_ANSWER, PASSAGES), retries=0) == "retry"
    assert validate(RagAnswer(NO_ANSWER, PASSAGES), retries=MAX_RETRIES) == "valid"


# --- Rewriter ---------------------------------------------------------------

HISTORY = [("How many days of paid leave do employees get?", "Employees get 25 days [1].")]


@pytest.mark.parametrize(
    "question",
    [
        "And in 2023?",
        "Why?",
        "What about the East region?",
        "Does it include public holidays?",
        "Can they carry them over to next year?",
        "Tell me more",
    ],
)
def test_follow_up_questions_are_detected(question):
    assert looks_like_follow_up(question, HISTORY)


@pytest.mark.parametrize(
    "question",
    [
        "What is the dress code?",
        "Which region had the highest sales?",
        "Who signed the contract with the supplier?",
    ],
)
def test_complete_questions_are_not_follow_ups(question):
    assert not looks_like_follow_up(question, HISTORY)


def test_nothing_is_a_follow_up_without_a_conversation():
    assert not looks_like_follow_up("And in 2023?", [])


def test_conversation_keeps_the_last_exchange_and_cuts_long_answers():
    history = [("Old question?", "Old answer."), ("New question?", "x" * 1000)]

    conversation = format_conversation(history)

    assert "Old" not in conversation
    assert conversation.startswith("User: New question?\nAssistant: ")
    assert conversation.endswith("...")
    assert len(conversation) < MAX_ANSWER_CHARS + 50


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("Does paid leave include holidays?", "Does paid leave include holidays?"),
        (
            "Rewritten question: Does paid leave include holidays?",
            "Does paid leave include holidays?",
        ),
        ('"Does paid leave include holidays?"', "Does paid leave include holidays?"),
        ("Does paid leave include holidays?\nIt does not.", "Does paid leave include holidays?"),
        ("   ", "Does it?"),  # empty: keep the question
        ("x" * 500, "Does it?"),  # far too long: probably an answer, not a question
    ],
)
def test_rewrite_is_cleaned_or_rejected(reply, expected):
    assert clean_rewrite(reply, "Does it?") == expected


def test_complete_question_is_kept_without_calling_the_llm():
    # A fake model with no replies fails if it is called.
    assert rewrite_question("What is the dress code?", HISTORY, fake_llm()) == (
        "What is the dress code?"
    )


def test_follow_up_is_rewritten_by_the_llm():
    llm = fake_llm("Does paid leave include public holidays?")

    rewritten = rewrite_question("Does it include public holidays?", HISTORY, llm)

    assert rewritten == "Does paid leave include public holidays?"


# --- Workflow ---------------------------------------------------------------


def test_greeting_gets_the_fixed_reply_without_search(store):
    state = run_workflow(store, "Hello!", fake_llm("CHAT"))

    assert state["route"] == "chat"
    assert state["answer"].text == CHAT_REPLY
    assert "passages" not in state


def test_chat_message_matching_the_documents_is_searched_anyway(store):
    # The fake embeddings give a score of 1.0 to a question identical to a passage.
    state = run_workflow(store, "Paid leave is 25 days.", fake_llm("CHAT", "25 days [1]."))

    assert state["route"] == "documents"
    assert state["answer"].text == "25 days [1]."


def test_document_question_is_retrieved_written_and_validated(store):
    state = run_workflow(store, "How many days off?", fake_llm("DOCUMENTS", "25 days [1]."))

    assert state["answer"].text == "25 days [1]."
    assert state["answer"].sources == ["[1] hr.pdf"]
    assert state["verdict"] == "valid"
    assert [step.split(":")[0] for step in state["steps"]] == [
        "Planner",
        "Retriever",
        "Writer",
        "Validator",
    ]


def test_calculation_question_uses_the_table_tool(store):
    llm = fake_llm("DOCUMENTS", "East had the highest total, 2250 [1].")

    state = run_workflow(store, "Which region had the highest sales?", llm, {"sales.csv": SALES})

    first_passage, score = state["passages"][0]
    assert first_passage.metadata == {"source": "sales.csv", "tool": "table statistics"}
    assert score == 1.0
    assert state["verdict"] == "valid"  # 2250 is in the computed statistics


def test_invented_number_is_flagged(store):
    state = run_workflow(store, "How many days off?", fake_llm("DOCUMENTS", "40 days [1]."))

    assert state["verdict"] == "flagged"
    assert state["answer"].text.endswith(NUMBERS_WARNING)


def test_no_answer_is_retried_once_then_accepted(store):
    state = run_workflow(store, "CEO salary?", fake_llm("DOCUMENTS", NO_ANSWER, NO_ANSWER))

    assert state["retries"] == MAX_RETRIES
    assert state["answer"].text == NO_ANSWER
    assert sum(step.startswith("Retriever") for step in state["steps"]) == 2


def test_follow_up_is_rewritten_before_the_other_agents(store):
    llm = fake_llm("How many days of paid leave are there?", "DOCUMENTS", "25 days [1].")

    state = run_workflow(store, "And how many days?", llm, history=HISTORY)

    assert state["question"] == "How many days of paid leave are there?"
    assert state["steps"][0] == 'Rewriter: understood as "How many days of paid leave are there?".'
    assert state["answer"].text == "25 days [1]."


def test_complete_question_skips_the_rewriter(store):
    state = run_workflow(
        store, "How many days off?", fake_llm("DOCUMENTS", "25 days [1]."), history=HISTORY
    )

    assert state["question"] == "How many days off?"
    assert state["steps"][0].startswith("Planner")
