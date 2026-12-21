"""Planner agent: decide how to handle a question before doing any work.

Routes:
- "documents": the user wants information, so search the documents.
- "chat": a greeting, thanks or question about the assistant itself; no search needed.

The LLM classifies the message. Sending a real question to "chat" is the worst
mistake (the user gets no answer), so the planner only chooses "chat" when the
LLM says so clearly, and the workflow double-checks it against the documents.
"""

from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from agentic_rag.rag.llm import get_llm

Route = Literal["documents", "chat"]

# Examples ("few-shot") make a small model much more reliable than rules alone:
# without them, Qwen 1.5B routed 4 real questions out of 7 to "chat".
PLANNER_SYSTEM_PROMPT = """Classify the user's message. Reply with one word, CHAT or DOCUMENTS.

CHAT: the message is ONLY a greeting, a thank-you, a goodbye, or asks who you are \
or what you can do.
DOCUMENTS: the message asks for any information, fact, summary or content, even if \
it also contains a greeting.

Examples:
"Hi!" -> CHAT
"Thank you, that helps" -> CHAT
"What can you do?" -> CHAT
"How many days off do I get?" -> DOCUMENTS
"Summarize the document." -> DOCUMENTS
"What is the title?" -> DOCUMENTS
"Who won the election?" -> DOCUMENTS
"Hello, what is the budget?" -> DOCUMENTS"""

PLANNER_PROMPT = ChatPromptTemplate.from_messages(
    [("system", PLANNER_SYSTEM_PROMPT), ("human", "{question}")]
)

# If a passage is at least this close to a "chat" message, the message is most
# likely a real question about the documents, so it is searched anyway.
CHAT_OVERRIDE_SCORE = 0.3

# Fixed reply for the "chat" route: no facts, so nothing can be invented.
CHAT_REPLY = (
    "Hello! I answer questions about the documents you upload in the sidebar "
    "(PDF, TXT, CSV or Excel). Ask me anything about their content, and I will "
    "cite the passages I used."
)


def plan(question: str, llm: BaseChatModel | None = None) -> Route:
    """Choose the route for a question. Anything unclear goes to "documents"."""
    reply = (PLANNER_PROMPT | (llm or get_llm())).invoke({"question": question.strip()})
    return "chat" if reply.content.strip().upper().startswith("CHAT") else "documents"
