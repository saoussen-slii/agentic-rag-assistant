"""Application settings, loaded from environment variables and the .env file.

Every configurable value lives here, so the rest of the code never reads
environment variables directly. Usage:

    from agentic_rag.config import settings
    print(settings.chunk_size)
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Project root: the folder that contains app.py and the .env file.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load the variables of the .env file into the environment.
# Variables already defined in the environment (e.g. on Hugging Face Spaces) are kept.
load_dotenv(PROJECT_ROOT / ".env")

# Default values, used when a variable is missing or empty.
DEFAULT_LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MODERATION_MODEL = "unitary/toxic-bert"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 4
DEFAULT_MAX_FILES = 10
DEFAULT_MAX_FILE_SIZE_MB = 10
DEFAULT_MAX_TABLE_ROWS = 5000
DEFAULT_MAX_QUESTION_CHARS = 1000
DEFAULT_LOG_LEVEL = "INFO"

# Accepted values of LOG_LEVEL, from the most to the least detailed.
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


@dataclass(frozen=True)
class Settings:
    """All configurable values of the application (read-only)."""

    # Hugging Face
    hf_token: str | None
    llm_model: str
    embedding_model: str
    moderation_model: str

    # Chunking and retrieval
    chunk_size: int
    chunk_overlap: int
    top_k: int

    # Upload limits
    max_files: int
    max_file_size_mb: int
    max_table_rows: int

    # Question limits
    max_question_chars: int

    # Logging
    log_level: str


def _get_str(name: str, default: str | None = None) -> str | None:
    """Read a text variable; an empty value counts as missing."""
    value = os.getenv(name, "").strip()
    return value or default


def _get_int(name: str, default: int) -> int:
    """Read a positive integer variable, or return the default value."""
    value = _get_str(name)
    if value is None:
        return default
    try:
        number = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}.") from exc
    if number <= 0:
        raise ValueError(f"{name} must be greater than 0, got {number}.")
    return number


def load_settings() -> Settings:
    """Build the settings from the environment and check that they are consistent."""
    loaded = Settings(
        hf_token=_get_str("HF_TOKEN"),
        llm_model=_get_str("LLM_MODEL", DEFAULT_LLM_MODEL),
        embedding_model=_get_str("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        moderation_model=_get_str("MODERATION_MODEL", DEFAULT_MODERATION_MODEL),
        chunk_size=_get_int("CHUNK_SIZE", DEFAULT_CHUNK_SIZE),
        chunk_overlap=_get_int("CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP),
        top_k=_get_int("TOP_K", DEFAULT_TOP_K),
        max_files=_get_int("MAX_FILES", DEFAULT_MAX_FILES),
        max_file_size_mb=_get_int("MAX_FILE_SIZE_MB", DEFAULT_MAX_FILE_SIZE_MB),
        max_table_rows=_get_int("MAX_TABLE_ROWS", DEFAULT_MAX_TABLE_ROWS),
        max_question_chars=_get_int("MAX_QUESTION_CHARS", DEFAULT_MAX_QUESTION_CHARS),
        log_level=_get_str("LOG_LEVEL", DEFAULT_LOG_LEVEL).upper(),
    )
    if loaded.chunk_overlap >= loaded.chunk_size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
    if loaded.log_level not in LOG_LEVELS:
        raise ValueError(f"LOG_LEVEL must be one of {', '.join(LOG_LEVELS)}.")
    return loaded


# Single shared instance, imported by the rest of the application.
settings = load_settings()
