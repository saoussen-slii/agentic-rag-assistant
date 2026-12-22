"""Agent workflow, built as a LangGraph graph.

Each agent is a node: a function that receives the shared state and returns the
fields it updates. Edges decide which agent runs next.

Workflow:
    START -> rewriter -> planner -> retriever -> (table_tool) -> writer -> validator -> END
                           |            ^                                     |
                           |            \\------- retry with more passages -----/
                           \\-> chat ---------------------------------------------> END
"""

import logging
from dataclasses import replace

import pandas as pd
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agentic_rag.agents.planner import CHAT_OVERRIDE_SCORE, CHAT_REPLY, Route, plan
from agentic_rag.agents.rewriter import rewrite_question
from agentic_rag.agents.state import AgentState
from agentic_rag.agents.tools import needs_table_tool, table_statistics
from agentic_rag.agents.validator import NUMBERS_WARNING, Verdict, unsupported_numbers, validate
from agentic_rag.config import settings
from agentic_rag.guardrails.questions import remove_injections
from agentic_rag.rag.pipeline import RagAnswer, write_answer
from agentic_rag.store.vector_store import search

logger = logging.getLogger(__name__)


def build_workflow(
    store: Chroma,
    llm: BaseChatModel | None = None,
    tables: dict[str, pd.DataFrame] | None = None,
) -> CompiledStateGraph:
    """Build the agent graph for one session.

    Args:
        store: The session's vector store, used by the retriever.
        llm: Chat model used by the agents. Defaults to the application model;
            tests pass a fake model instead.
        tables: The uploaded tables (CSV and Excel), used by the table tool.
    """
    tables = tables or {}

    # The agents are defined inside this function so they can use `store`, `llm`
    # and `tables`.

    def rewriter(state: AgentState) -> AgentState:
        """Rewriter agent: make a follow-up question complete, using the conversation."""
        question = state["question"]
        rewritten = rewrite_question(question, state.get("history", []), llm)
        if rewritten == question:
            return {}
        return {"question": rewritten, "steps": [f'Rewriter: understood as "{rewritten}".']}

    def planner(state: AgentState) -> AgentState:
        """Planner agent: decide whether the question needs the documents and the tools."""
        question = state["question"]
        route = plan(question, llm)
        reason = "search the documents" if route == "documents" else "no search needed"

        # Safety net: a "chat" message that matches a passage well is a real question.
        if route == "chat":
            best = search(store, question, k=1)
            if best and best[0][1] >= CHAT_OVERRIDE_SCORE:
                route, reason = "documents", "the message matches the documents, searching them"

        use_tables = route == "documents" and needs_table_tool(question, tables)
        if use_tables:
            reason += " and compute table statistics"
        return {"route": route, "use_tables": use_tables, "steps": [f"Planner: {reason}."]}

    def chat(state: AgentState) -> AgentState:
        """Reply to greetings and questions about the assistant, without searching."""
        return {"answer": RagAnswer(text=CHAT_REPLY), "steps": ["Assistant: replied directly."]}

    def retriever(state: AgentState) -> AgentState:
        """Retriever agent: find the passages closest in meaning to the question."""
        # On a retry, the search is widened: twice as many passages.
        retries = state.get("retries", 0)
        passages = search(store, state["question"], k=settings.top_k * (1 + retries))
        steps = [f"Retriever: found {len(passages)} passage(s)."]

        # Guardrail: instructions hidden in a document never reach the writer.
        cleaned, removed = [], 0
        for chunk, score in passages:
            text, count = remove_injections(chunk.page_content)
            if count:
                chunk = Document(page_content=text, metadata=chunk.metadata)
                removed += count
            cleaned.append((chunk, score))
        if removed:
            logger.warning("Removed %d instruction-like sentence(s) from passages", removed)
            steps.append(
                f"Guardrail: removed {removed} sentence(s) that gave instructions to the "
                "assistant from the passages."
            )
        return {"passages": cleaned, "steps": steps}

    def table_tool(state: AgentState) -> AgentState:
        """Table tool: compute exact statistics with pandas, as extra passages.

        They are put first, so the writer reads the exact numbers before the rows.
        """
        computed = [
            (
                Document(
                    page_content=table_statistics(name, table, state["question"]),
                    metadata={"source": name, "tool": "table statistics"},
                ),
                # Not a similarity score: the statistics are exact, so they rank first.
                1.0,
            )
            for name, table in tables.items()
        ]
        return {
            "passages": computed + state["passages"],
            "steps": [f"Table tool: computed statistics for {len(computed)} table(s)."],
        }

    def writer(state: AgentState) -> AgentState:
        """Writer agent: write a grounded answer from the passages, with citations."""
        answer = write_answer(state["question"], state["passages"], llm)
        cited = ", ".join(f"[{number}]" for number in answer.cited)
        step = f"Writer: answered from passage(s) {cited}." if cited else "Writer: no answer found."
        return {"answer": answer, "steps": [step]}

    def validator(state: AgentState) -> AgentState:
        """Validator agent: check the answer, then accept it, flag it or ask for a retry."""
        answer, retries = state["answer"], state.get("retries", 0)
        verdict = validate(answer, retries)

        if verdict == "retry":
            step = "Validator: nothing found, searching again with more passages."
            return {"verdict": verdict, "retries": retries + 1, "steps": [step]}
        if verdict == "flagged":
            numbers = ", ".join(unsupported_numbers(answer.text, answer.passages))
            flagged = replace(answer, text=f"{answer.text}\n\n{NUMBERS_WARNING}")
            step = f"Validator: number(s) not found in the documents: {numbers}."
            return {"verdict": verdict, "answer": flagged, "steps": [step]}
        return {"verdict": verdict, "steps": ["Validator: answer checked."]}

    def after_planner(state: AgentState) -> Route:
        """Conditional edge: the planner's route names the next node."""
        return state["route"]

    def after_retriever(state: AgentState) -> str:
        """Conditional edge: use the table tool only when the planner asked for it."""
        return "table_tool" if state["use_tables"] else "writer"

    def after_validator(state: AgentState) -> Verdict:
        """Conditional edge: a retry goes back to the retriever, anything else ends."""
        return state["verdict"]

    graph = StateGraph(AgentState)
    graph.add_node("rewriter", rewriter)
    graph.add_node("planner", planner)
    graph.add_node("chat", chat)
    graph.add_node("retriever", retriever)
    graph.add_node("table_tool", table_tool)
    graph.add_node("writer", writer)
    graph.add_node("validator", validator)

    graph.add_edge(START, "rewriter")
    graph.add_edge("rewriter", "planner")
    # Conditional edges: the next node depends on a decision.
    graph.add_conditional_edges(
        "planner", after_planner, {"documents": "retriever", "chat": "chat"}
    )
    graph.add_conditional_edges(
        "retriever", after_retriever, {"table_tool": "table_tool", "writer": "writer"}
    )
    graph.add_edge("table_tool", "writer")
    graph.add_edge("writer", "validator")
    graph.add_conditional_edges(
        "validator", after_validator, {"retry": "retriever", "valid": END, "flagged": END}
    )
    graph.add_edge("chat", END)
    return graph.compile()


def run_workflow(
    store: Chroma,
    question: str,
    llm: BaseChatModel | None = None,
    tables: dict[str, pd.DataFrame] | None = None,
    history: list[tuple[str, str]] | None = None,
) -> AgentState:
    """Run the agents on one question and return the final state.

    `history` holds the previous (question, answer) pairs, oldest first; the
    rewriter uses it to understand follow-up questions.
    """
    return build_workflow(store, llm, tables).invoke(
        {"question": question, "history": history or [], "steps": []}
    )
