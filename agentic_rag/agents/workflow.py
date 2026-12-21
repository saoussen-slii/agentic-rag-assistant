"""Agent workflow, built as a LangGraph graph.

Each agent is a node: a function that receives the shared state and returns the
fields it updates. Edges decide which agent runs next.

Current workflow:
    START -> retriever -> writer -> END

The planner and the validator are added in the next steps.
"""

from langchain_chroma import Chroma
from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agentic_rag.agents.state import AgentState
from agentic_rag.rag.pipeline import write_answer
from agentic_rag.store.vector_store import search


def build_workflow(store: Chroma, llm: BaseChatModel | None = None) -> CompiledStateGraph:
    """Build the agent graph for one session's vector store.

    Args:
        store: The session's vector store, used by the retriever.
        llm: Chat model used by the agents. Defaults to the application model;
            tests pass a fake model instead.
    """

    # The agents are defined inside this function so they can use `store` and `llm`.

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

    graph = StateGraph(AgentState)
    graph.add_node("retriever", retriever)
    graph.add_node("writer", writer)
    graph.add_edge(START, "retriever")
    graph.add_edge("retriever", "writer")
    graph.add_edge("writer", END)
    return graph.compile()


def run_workflow(store: Chroma, question: str, llm: BaseChatModel | None = None) -> AgentState:
    """Run the agents on one question and return the final state."""
    return build_workflow(store, llm).invoke({"question": question, "steps": []})
