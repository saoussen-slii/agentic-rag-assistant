"""Agent workflow, built as a LangGraph graph.

Each agent is a node: a function that receives the shared state and returns the
fields it updates. Edges decide which agent runs next.

Current workflow:
    START -> planner -> retriever -> writer -> END
                    \\-> chat ----------------> END

The table tool and the validator are added in the next steps.
"""

from langchain_chroma import Chroma
from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agentic_rag.agents.planner import CHAT_OVERRIDE_SCORE, CHAT_REPLY, Route, plan
from agentic_rag.agents.state import AgentState
from agentic_rag.rag.pipeline import RagAnswer, write_answer
from agentic_rag.store.vector_store import search


def build_workflow(store: Chroma, llm: BaseChatModel | None = None) -> CompiledStateGraph:
    """Build the agent graph for one session's vector store.

    Args:
        store: The session's vector store, used by the retriever.
        llm: Chat model used by the agents. Defaults to the application model;
            tests pass a fake model instead.
    """

    # The agents are defined inside this function so they can use `store` and `llm`.

    def planner(state: AgentState) -> AgentState:
        """Planner agent: decide whether the question needs the documents."""
        route = plan(state["question"], llm)
        reason = "search the documents" if route == "documents" else "no search needed"

        # Safety net: a "chat" message that matches a passage well is a real question.
        if route == "chat":
            best = search(store, state["question"], k=1)
            if best and best[0][1] >= CHAT_OVERRIDE_SCORE:
                route, reason = "documents", "the message matches the documents, searching them"

        return {"route": route, "steps": [f"Planner: {reason}."]}

    def chat(state: AgentState) -> AgentState:
        """Reply to greetings and questions about the assistant, without searching."""
        return {"answer": RagAnswer(text=CHAT_REPLY), "steps": ["Assistant: replied directly."]}

    def retriever(state: AgentState) -> AgentState:
        """Retriever agent: find the passages closest in meaning to the question."""
        passages = search(store, state["question"])
        return {
            "passages": passages,
            "steps": [f"Retriever: found {len(passages)} passage(s)."],
        }

    def writer(state: AgentState) -> AgentState:
        """Writer agent: write a grounded answer from the passages, with citations."""
        answer = write_answer(state["question"], state["passages"], llm)
        cited = ", ".join(f"[{number}]" for number in answer.cited)
        step = f"Writer: answered from passage(s) {cited}." if cited else "Writer: no answer found."
        return {"answer": answer, "steps": [step]}

    def after_planner(state: AgentState) -> Route:
        """Conditional edge: the planner's route names the next node."""
        return state["route"]

    graph = StateGraph(AgentState)
    graph.add_node("planner", planner)
    graph.add_node("chat", chat)
    graph.add_node("retriever", retriever)
    graph.add_node("writer", writer)

    graph.add_edge(START, "planner")
    # Conditional edge: the next node depends on the planner's decision.
    graph.add_conditional_edges(
        "planner", after_planner, {"documents": "retriever", "chat": "chat"}
    )
    graph.add_edge("retriever", "writer")
    graph.add_edge("writer", END)
    graph.add_edge("chat", END)
    return graph.compile()


def run_workflow(store: Chroma, question: str, llm: BaseChatModel | None = None) -> AgentState:
    """Run the agents on one question and return the final state."""
    return build_workflow(store, llm).invoke({"question": question, "steps": []})
