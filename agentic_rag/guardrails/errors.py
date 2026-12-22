"""Graceful error handling: a short, clear message for the user, the details in the logs.

Expected problems (an unreadable file, a rejected question...) already have their
own exceptions and messages. This module handles the unexpected ones: a bug, a model
that cannot be downloaded, a lack of memory... The user never sees a stack trace,
which would be confusing and could reveal details of the server. Instead:

- the full error, with its stack trace, is written to the logs;
- the user gets a friendly message with a short error id, e.g. "(error id: 3f9a1c2e)",
  which can be searched in the logs to find the matching stack trace.
"""

import logging
import uuid

logger = logging.getLogger(__name__)

GENERIC_MESSAGE = "Something went wrong while {action}. Please try again."
MEMORY_MESSAGE = (
    "The server ran out of memory while {action}. Please try again with fewer or smaller documents."
)
LOADING_MESSAGE = (
    "A model or file could not be loaded while {action}. "
    "Please check the internet connection and try again."
)


def friendly_error(error: Exception, action: str) -> str:
    """Log an unexpected error and return a message that is safe to show to the user.

    Call it inside an `except` block, so the stack trace is logged.

    Args:
        error: The exception that was caught.
        action: What the app was doing, completing "Something went wrong while ...",
            e.g. "answering your question" or "reading report.pdf".

    Returns:
        A message for the user, ending with the error id to search in the logs.
    """
    error_id = uuid.uuid4().hex[:8]
    # logger.exception() also writes the stack trace of the error being handled.
    logger.exception("Error %s while %s: %s", error_id, action, type(error).__name__)

    if isinstance(error, MemoryError):
        template = MEMORY_MESSAGE
    elif isinstance(error, OSError):
        # Raised by transformers and the Hugging Face Hub when a model cannot be
        # downloaded (no connection) or read from the disk.
        template = LOADING_MESSAGE
    else:
        template = GENERIC_MESSAGE
    return f"{template.format(action=action)} (error id: {error_id})"
