"""Validator agent: check an answer before it reaches the user.

The checks are done by code, not by the LLM: a 1.5B model is not reliable enough
to judge its own answers, while these rules always give the same verdict.

Verdicts:
- "retry": nothing was found; search again with more passages (once).
- "flagged": the answer contains numbers that appear in none of the passages,
  a common sign of hallucination. The user is warned.
- "valid": no problem detected.
"""

import re
from typing import Literal

from langchain_core.documents import Document

from agentic_rag.rag.pipeline import RagAnswer
from agentic_rag.rag.prompts import NO_ANSWER

Verdict = Literal["valid", "retry", "flagged"]

# How many times the workflow may search again with more passages.
MAX_RETRIES = 1

# Added to an answer whose numbers could not be found in the documents.
NUMBERS_WARNING = (
    "Warning: some numbers in this answer could not be found in your documents. "
    "Please check them against the sources."
)

# A number such as 25, 1,200, 1200.50 or 3.5.
NUMBER_PATTERN = re.compile(r"\d[\d,]*(?:\.\d+)?")
# A citation such as [1], removed before looking for numbers.
CITATION_PATTERN = re.compile(r"\[\d+\]")


def unsupported_numbers(answer: str, passages: list[tuple[Document, float]]) -> list[str]:
    """Return the numbers of the answer that appear in none of the passages.

    Numbers are compared by value, so "1,200", "1200" and "1200.0" match.
    Citation numbers like [2] are ignored.
    """
    known = {_value(n) for chunk, _ in passages for n in NUMBER_PATTERN.findall(chunk.page_content)}
    found = NUMBER_PATTERN.findall(CITATION_PATTERN.sub("", answer))
    return [n for n in dict.fromkeys(found) if _value(n) not in known]


def validate(answer: RagAnswer, retries: int) -> Verdict:
    """Give a verdict on an answer.

    Args:
        answer: The writer's answer and the passages it was written from.
        retries: How many times the workflow has already searched again.
    """
    if NO_ANSWER in answer.text:
        return "retry" if retries < MAX_RETRIES else "valid"
    if unsupported_numbers(answer.text, answer.passages):
        return "flagged"
    return "valid"


def _value(number: str) -> float:
    """Numeric value of a number written with or without thousands separators."""
    return float(number.replace(",", "").rstrip("."))
