"""Tests for the settings (agentic_rag/config.py)."""

import pytest

from agentic_rag.config import (
    DEFAULT_LOG_LEVEL,
    DEFAULT_MAX_FILE_SIZE_MB,
    DEFAULT_MAX_FILES,
    DEFAULT_MAX_QUESTION_CHARS,
    DEFAULT_MAX_TABLE_ROWS,
    DEFAULT_MODERATION_MODEL,
    load_settings,
)

# Variables read by load_settings() that the tests below change.
VARIABLES = [
    "MAX_FILES",
    "MAX_FILE_SIZE_MB",
    "MAX_TABLE_ROWS",
    "MAX_QUESTION_CHARS",
    "MODERATION_MODEL",
    "LOG_LEVEL",
]


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """Start every test with these variables empty, whatever the local .env file says."""
    for name in VARIABLES:
        monkeypatch.setenv(name, "")


def test_empty_variables_give_the_default_values():
    settings = load_settings()

    assert settings.max_files == DEFAULT_MAX_FILES
    assert settings.max_file_size_mb == DEFAULT_MAX_FILE_SIZE_MB
    assert settings.max_table_rows == DEFAULT_MAX_TABLE_ROWS
    assert settings.max_question_chars == DEFAULT_MAX_QUESTION_CHARS
    assert settings.moderation_model == DEFAULT_MODERATION_MODEL
    assert settings.log_level == DEFAULT_LOG_LEVEL


def test_variables_override_the_defaults(monkeypatch):
    monkeypatch.setenv("MAX_FILES", "3")
    monkeypatch.setenv("MAX_QUESTION_CHARS", "500")
    monkeypatch.setenv("LOG_LEVEL", "debug")

    settings = load_settings()

    assert settings.max_files == 3
    assert settings.max_question_chars == 500
    # The level is accepted in any case and stored in capitals, as logging expects.
    assert settings.log_level == "DEBUG"


@pytest.mark.parametrize("value", ["ten", "0", "-5"])
def test_limits_must_be_positive_integers(monkeypatch, value):
    monkeypatch.setenv("MAX_FILES", value)

    with pytest.raises(ValueError, match="MAX_FILES"):
        load_settings()


def test_unknown_log_level_is_rejected(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "verbose")

    with pytest.raises(ValueError, match="LOG_LEVEL must be one of"):
        load_settings()
