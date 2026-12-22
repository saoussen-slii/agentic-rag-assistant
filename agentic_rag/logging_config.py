"""Logging setup: one format and one level for every module of the application.

Logs go to the console (standard error), where Streamlit prints its own messages
and where Hugging Face Spaces shows them in the "Logs" tab. No log file is
written: the disk of a free Space is erased at every restart.

Each module gets its logger with logging.getLogger(__name__), e.g.
"agentic_rag.guardrails.errors". All of them are children of the "agentic_rag"
logger configured here.

Privacy: questions and answers are never logged as text, only their length,
route, timings and the category of a block. File names are logged.
"""

import logging

from agentic_rag.config import settings

LOG_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"


def setup_logging(level: str = settings.log_level) -> None:
    """Configure the application's logger. Safe to call several times.

    Streamlit runs app.py again on every interaction, so the handler is only
    added the first time; otherwise every line would be printed several times.
    """
    logger = logging.getLogger("agentic_rag")
    logger.setLevel(level)
    if logger.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logger.addHandler(handler)
    # Do not pass the messages on to the root logger, which may print them a second time.
    logger.propagate = False
