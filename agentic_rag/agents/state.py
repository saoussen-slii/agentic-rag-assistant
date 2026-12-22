"""Shared state of the agent workflow.

LangGraph passes this state from one agent (node) to the next. Each agent reads
the fields it needs and returns only the fields it changes; LangGraph merges
them into the state.
"""

import operator
from typing import Annotated, TypedDict

from langchain_core.documents import Document

from agentic_rag.rag.pipeline import RagAnswer


class AgentState(TypedDict, total=False):
    """Everything the agents know about the current question."""

    # Input: the question, and the previous (question, answer) pairs, oldest first.
    # The rewriter may replace the question with a complete one.
    question: str
    history: list[tuple[str, str]]

    # Planner: "documents" (search them) or "chat" (reply directly).
    route: str
    # Planner: whether the table statistics tool should run.
    use_tables: bool

    # Retriever: (chunk, relevance score) pairs, best first.
    passages: list[tuple[Document, float]]

    # Writer: the answer and its citations.
    answer: RagAnswer

    # Validator: "valid", "retry" or "flagged", and how many retries were made.
    verdict: str
    retries: int

    # Trace of the steps taken, shown to the user to explain the answer.
    # "operator.add" tells LangGraph to append each agent's steps to the list
    # instead of replacing it.
    steps: Annotated[list[str], operator.add]
