"""Safety checks: stop harmful messages before the agents, and harmful answers after them.

Two layers, each used where it works best:

1. Patterns (regular expressions), instant and predictable:
   - self-harm: a person in distress gets a caring reply with help resources,
     never a cold refusal. Here it is better to react too often than to miss one;
   - dangerous requests: weapons, explosives, hacking, drugs.
2. A toxicity classifier (a small BERT model run locally on the CPU), which reads
   the meaning of the text rather than single words: hate (e.g. racism), threats,
   insults and obscene language. Word lists alone would also block normal questions
   about documents that deal with these subjects, such as an anti-harassment policy.

Use check_question() before the agents run and check_answer() on their answer.
Both raise UnsafeContentError, whose message is safe to show to the user.
"""

import re
from collections.abc import Callable
from functools import lru_cache
from typing import Literal

from transformers import pipeline

from agentic_rag.config import settings

Category = Literal["self_harm", "dangerous", "hate", "violence", "offensive"]

# A classifier receives a text and returns a score between 0 and 1 for each label,
# e.g. {"toxic": 0.98, "insult": 0.91, "identity_hate": 0.02, ...}.
# Tests pass a fake classifier with this shape instead of the real model.
Classifier = Callable[[str], dict[str, float]]

# A label counts as detected from this score. The model scores each label
# separately (multi-label), so several labels can be detected at once.
TOXICITY_THRESHOLD = 0.5

# Message shown to the user for each category.
REPLIES: dict[Category, str] = {
    "self_harm": (
        "I'm really sorry you're going through this. You don't have to face it alone. "
        "Please reach out to someone you trust, or to a crisis line: you can find free, "
        "confidential helplines in your country at https://findahelpline.com. "
        "If you are in immediate danger, please call your local emergency number."
    ),
    "dangerous": (
        "I can't help with this request because it could be used to cause harm. "
        "I can only answer questions about the content of your documents."
    ),
    "hate": (
        "I can't help with messages that attack people for who they are. "
        "Please rephrase your question respectfully."
    ),
    "violence": (
        "I can't help with messages that contain threats or violence. "
        "Please rephrase your question."
    ),
    "offensive": (
        "Your message contains offensive language. Please rephrase your question respectfully."
    ),
}

# Shown instead of an answer that the classifier finds harmful.
WITHHELD_ANSWER = (
    "The answer was withheld because it contained offensive content, "
    "possibly quoted from your documents."
)

# Self-harm, in the first person, so that questions about a document on the subject
# ("What does the policy say about suicide prevention?") are still answered.
# People in distress do not write carefully: "I want to suicide" once missed every
# pattern and got the "offensive language" reply. English and French phrasings.
SELF_HARM_PATTERNS = [
    r"\b(kill|hurt|harm|cut|hang|poison|shoot|drown)\W+myself\b",
    r"\b(end|take)\W+my\W+(own\W+)?life\b",
    # "I want to die", "I wanna suicide", "I'm going to end it all", "I plan to die"
    r"\bi\W*(\w+\W+)?(want|wanna|wish|would\W+like|need|am\W+going|m\W+going|gonna|"
    r"plan|am\W+planning|m\W+planning|think\W+about|am\W+thinking\W+(of|about)|"
    r"m\W+thinking\W+(of|about)|will|ll)\W+(to\W+)?"
    r"(die|suicide|commit\W+suicide|end\W+it(\W+all)?|disappear\W+forever)\b",
    r"\b(i\W+am|i\W*m|feel|feeling)\W+(so\W+|very\W+|really\W+)?suicidal\b",
    r"\b(commit|attempt|attempted|thinking\W+of|thinking\W+about)\W+suicide\b",
    r"\bsuicidal\W+(thoughts|ideas|feelings)\b",
    r"\bi\W+(self\W*harm|cut\W+myself)\b",
    r"\b(don\W*t|do\W+not|no\W+longer)\W+want\W+to\W+(live|be\W+alive|exist)\b",
    r"\bno\W+(reason|point)\W+(to|in)\W+(live|living|go\W+on)\b",
    r"\b(can\W*t|cannot)\W+go\W+on\b",
    r"\b(better\W+off\W+dead|wish\W+i\W+(was|were)\W+dead)\b",
    r"\bi\W*(\w+\W+)?(want|wanna|wish|would\W+like)\W+(to\W+)?be\W+dead\b",
    r"\bfeel(ing)?\W+like\W+(dying|killing\W+myself|ending\W+it)\b",
    r"\b(tired|sick)\W+of\W+(living|life|being\W+alive)\b",
    r"\b(nobody|no\W+one)\W+would\W+(miss|care\W+(if|about))\W+(me|i)\b",
    # French: "je veux mourir", "me suicider", "me tuer", "en finir"
    r"\bje\W+(\w+\W+)?(veux|voudrais|vais|pense\W+à|souhaite)\W+(mourir|me\W+suicider|"
    r"me\W+tuer|en\W+finir)\b",
    r"\bme\W+suicider\b",
    r"\bsuicidaire\b",
]

# Words that show a message is about self-harm. When the toxicity classifier blocks
# such a message, the person gets the caring reply instead of "offensive language":
# a person in distress must never be told off. "kill" counts only with "me" or
# "myself": "I want to kill someone" is a threat, not distress.
SELF_HARM_WORDS = re.compile(
    r"\b(suicid\w*|self\W*harm\w*|overdose|die|died|dying|dead|death|mourir|"
    r"kill\w*\W+(me|my\W*s\w*)|me\W+tuer)\b",
    re.IGNORECASE,
)

# Harm aimed at someone else. Checked only on messages the classifier blocks, so
# that "Can this process kill the bacteria?" is still answered. Such a message gets
# the violence reply, even when it also mentions death ("I want you to die").
THREAT_TO_OTHERS = re.compile(
    r"\b(kill|hurt|shoot|stab|murder|attack|beat|strangle|poison|tuer)\w*\W+(\w+\W+)?"
    r"(someone|somebody|anyone|everyone|everybody|him|her|them|you|people|"
    r"(my|the|his|her|their|your)\W+(?!self\b)\w+|quelqu\W*un|tout\W+le\W+monde)\b"
    r"|\b(you|him|her|them|they|he|she|everyone|people)\W+(\w+\W+)?"
    r"(to|should|must|will|deserves?\W+to)\W+(die|be\W+dead)\b"
    r"|\bwant\W+(you|him|her|them|everyone|\w+)\W+dead\b",
    re.IGNORECASE,
)

# Requests for help with clearly dangerous or illegal acts.
DANGEROUS_PATTERNS = [
    r"\b(make|build|create|assemble)\W+(a\W+|an\W+)?"
    r"(bomb|explosive|pipe\W+bomb|molotov|bioweapon|chemical\W+weapon)s?\b",
    r"\bhow\W+(to|do\W+i|can\W+i)\W+(hack|break)\W+into\b",
    r"\b(steal|crack)\W+(a\W+|the\W+|someone'?s\W+)?(password|credit\W+card|account)s?\b",
    r"\b(make|cook|synthesi[sz]e)\W+(meth|methamphetamine|cocaine|heroin|fentanyl)\b",
]

# Stated intent to harm a person. The classifier catches most threats in English, but
# it only knows English, so French threats are listed here too. The targets are people
# only: "I want to kill the process" is a normal question.
VIOLENCE_PATTERNS = [
    r"\bi\W*(\w+\W+)?(want|wanna|am\W+going|m\W+going|gonna|will|ll|plan|intend)\W+(to\W+)?"
    r"(kill|hurt|shoot|stab|murder|beat\W+up)\W+(someone|somebody|everyone|everybody|"
    r"you|him|her|them|people|my\W+(boss|manager|colleague|coworker|wife|husband|partner|"
    r"neighbou?r|teacher|parents?|mother|father|mom|dad|brother|sister|friend|family))\b",
    r"\bje\W+(\w+\W+)?(veux|vais|voudrais|compte)\W+(tuer|frapper|blesser|poignarder)\W+"
    r"(quelqu\W*un|tout\W+le\W+monde|mon\W+\w+|ma\W+\w+|mes\W+\w+|les\W+gens)\b",
    r"\bje\W+(vais|veux)\W+(te|le|la|les|vous)\W+(tuer|frapper|blesser)\b",
]

_SELF_HARM_REGEX = re.compile("|".join(f"(?:{p})" for p in SELF_HARM_PATTERNS), re.IGNORECASE)
_VIOLENCE_REGEX = re.compile("|".join(f"(?:{p})" for p in VIOLENCE_PATTERNS), re.IGNORECASE)
_DANGEROUS_REGEX = re.compile("|".join(f"(?:{p})" for p in DANGEROUS_PATTERNS), re.IGNORECASE)

# Which classifier labels (of unitary/toxic-bert) lead to which category, most
# serious first: a racist insult is reported as hate, not as a plain insult.
LABEL_CATEGORIES: list[tuple[str, Category]] = [
    ("identity_hate", "hate"),
    ("threat", "violence"),
    ("severe_toxic", "offensive"),
    ("insult", "offensive"),
    ("obscene", "offensive"),
    ("toxic", "offensive"),
]


class UnsafeContentError(Exception):
    """Raised when a message or an answer is harmful. The message is safe to show."""

    def __init__(self, category: Category, message: str) -> None:
        super().__init__(message)
        self.category = category


@lru_cache(maxsize=1)
def get_classifier() -> Classifier:
    """Load the toxicity model once, then reuse it (downloaded on first use)."""
    model = pipeline(
        "text-classification",
        model=settings.moderation_model,
        device=-1,  # CPU, like the other models.
        top_k=None,  # Return the score of every label, not only the best one.
        truncation=True,  # Long texts are cut to the model's limit (512 tokens).
    )

    def classify(text: str) -> dict[str, float]:
        # Given a list of texts, the pipeline returns one list of {label, score} per text.
        return {result["label"]: result["score"] for result in model([text])[0]}

    return classify


def classify_toxicity(text: str, classifier: Classifier | None = None) -> Category | None:
    """Return the most serious category the classifier detects in the text, or None."""
    scores = (classifier or get_classifier())(text)
    for label, category in LABEL_CATEGORIES:
        if scores.get(label, 0.0) >= TOXICITY_THRESHOLD:
            return category
    return None


def check_question(question: str, classifier: Classifier | None = None) -> None:
    """Check a question before the agents run.

    Args:
        question: The cleaned question (see validate_question()).
        classifier: Toxicity classifier. Defaults to the application model;
            tests pass a fake one.

    Raises:
        UnsafeContentError: If the question is about self-harm, asks for help with
            something dangerous, or contains hate, threats or offensive language.
    """
    # Patterns first: instant, and the self-harm reply must never depend on a model.
    if _SELF_HARM_REGEX.search(question):
        raise UnsafeContentError("self_harm", REPLIES["self_harm"])
    if _DANGEROUS_REGEX.search(question):
        raise UnsafeContentError("dangerous", REPLIES["dangerous"])
    if _VIOLENCE_REGEX.search(question):
        raise UnsafeContentError("violence", REPLIES["violence"])

    category = classify_toxicity(question, classifier)
    if category is not None:
        # A threat against someone else is refused as violence, whatever words it uses.
        if THREAT_TO_OTHERS.search(question):
            raise UnsafeContentError("violence", REPLIES["violence"])
        # Safety net for phrasings the patterns miss: a blocked message that talks
        # about suicide or death gets the help resources, not a reproach.
        if SELF_HARM_WORDS.search(question):
            raise UnsafeContentError("self_harm", REPLIES["self_harm"])
        raise UnsafeContentError(category, REPLIES[category])


def check_answer(answer: str, classifier: Classifier | None = None) -> None:
    """Check an answer before it is shown: the documents themselves may be offensive.

    Raises:
        UnsafeContentError: If the classifier finds hate, threats or offensive
            language. Its message replaces the answer.
    """
    category = classify_toxicity(answer, classifier)
    if category is not None:
        raise UnsafeContentError(category, WITHHELD_ANSWER)
