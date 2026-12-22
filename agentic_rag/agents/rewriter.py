"""Rewriter agent: turn a follow-up question into a complete one.

A follow-up such as "And in 2023?" only makes sense with the previous messages.
The search and the writer only see the current question, so the rewriter uses the
last exchanges to make it complete first: "What were the sales of the West region
in 2023?".

Calling the LLM takes several seconds on a CPU, so the rewriter only runs when the
question looks like a follow-up: there is a conversation, and the question is very
short or refers to something said before ("it", "that", "what about"...).
Complete questions are passed on unchanged, without calling the LLM.
"""

import re

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from agentic_rag.rag.llm import get_llm

# Only the last exchange is given. The application stores each question in its
# complete (rewritten) form, so the last one already carries the earlier context;
# with two exchanges, the small model often took the year or place from the older one.
MAX_HISTORY_TURNS = 1
# Long answers are cut: the beginning is enough to know what was discussed.
MAX_ANSWER_CHARS = 300

# A question of at most this many words cannot be complete on its own
# ("And in 2023?", "Why?", "What about West?").
SHORT_QUESTION_WORDS = 3

# Words and openings that point back to the previous messages.
REFERENCE_PATTERN = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those|he|she|him|her|his|"
    r"there|same|previous|above|earlier|also|too|else|another|other|more)\b"
    r"|^\s*(and|but|or|so|what about|how about|why|how come)\b",
    re.IGNORECASE,
)

REWRITER_SYSTEM_PROMPT = """You rewrite the user's last question so it can be \
understood without the conversation.

Rules:
- Replace words like "it", "that", "they" or "there" with what they refer to in the \
conversation.
- Add what is missing from the conversation (the subject, the place, the year...).
- Keep the user's meaning. Do not answer the question.
- If the question is already complete, or is a greeting or a thank-you, return it \
unchanged.
- Reply with the rewritten question only, on one line.

Example:
Conversation:
User: What were the sales of the West region in 2024?
Assistant: The West region sold 1,200 units in 2024 [1].
Last question: And in 2023?
Rewritten question: What were the sales of the West region in 2023?"""

REWRITER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", REWRITER_SYSTEM_PROMPT),
        ("human", "Conversation:\n{conversation}\nLast question: {question}\nRewritten question:"),
    ]
)

# A rewrite much longer than the question is probably an answer, not a question.
MAX_LENGTH_FACTOR = 3
MAX_EXTRA_CHARS = 150


def looks_like_follow_up(question: str, history: list[tuple[str, str]]) -> bool:
    """Whether the question probably depends on the previous messages."""
    if not history:
        return False
    return (
        len(question.split()) <= SHORT_QUESTION_WORDS
        or REFERENCE_PATTERN.search(question) is not None
    )


def format_conversation(history: list[tuple[str, str]]) -> str:
    """Write the last exchanges as "User: ..." and "Assistant: ..." lines."""
    lines = []
    for question, answer in history[-MAX_HISTORY_TURNS:]:
        if len(answer) > MAX_ANSWER_CHARS:
            answer = answer[:MAX_ANSWER_CHARS].rstrip() + "..."
        lines.append(f"User: {question}")
        lines.append(f"Assistant: {answer}")
    return "\n".join(lines)


def clean_rewrite(text: str, question: str) -> str:
    """Keep the model's rewrite only if it looks like one question; else the original."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return question
    # The model sometimes repeats the label from the prompt, or adds quotes.
    rewrite = re.sub(r"^rewritten question:\s*", "", lines[0], flags=re.IGNORECASE)
    rewrite = rewrite.strip().strip("\"'").strip()
    too_long = len(rewrite) > MAX_LENGTH_FACTOR * len(question) + MAX_EXTRA_CHARS
    return question if not rewrite or too_long else rewrite


def rewrite_question(
    question: str,
    history: list[tuple[str, str]],
    llm: BaseChatModel | None = None,
) -> str:
    """Return the question made complete with the conversation, or unchanged.

    Args:
        question: The user's latest question.
        history: Previous (question, answer) pairs, oldest first.
        llm: Chat model; defaults to the application model.
    """
    if not looks_like_follow_up(question, history):
        return question
    reply = (REWRITER_PROMPT | (llm or get_llm())).invoke(
        {"conversation": format_conversation(history), "question": question.strip()}
    )
    return clean_rewrite(reply.content, question)
