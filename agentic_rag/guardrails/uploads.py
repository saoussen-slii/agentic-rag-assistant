"""Upload checks: reject files that are too many, too big or too long to index.

The app runs on a small CPU machine (a free Hugging Face Space), where every row
and every chunk must be turned into an embedding. These limits keep memory use and
indexing time reasonable, and stop a single upload from blocking the app.

Every check raises UploadValidationError, whose message is safe to show to the user.
The default limits come from the settings (see config.py and .env.example).
"""

import pandas as pd

from agentic_rag.config import settings

BYTES_PER_MB = 1024 * 1024


class UploadValidationError(Exception):
    """Raised when an upload breaks a limit. The message is safe to show to the user."""


def check_file_count(count: int, max_files: int = settings.max_files) -> None:
    """Check that the user did not upload more files than allowed.

    Args:
        count: Number of files currently in the uploader.
        max_files: Highest number of files accepted.

    Raises:
        UploadValidationError: If there are more than max_files files.
    """
    if count > max_files:
        raise UploadValidationError(
            f"{count} files uploaded, but the limit is {max_files}. "
            f"Only the first {max_files} files are used."
        )


def check_file_size(size: int, filename: str, max_size_mb: int = settings.max_file_size_mb) -> None:
    """Check that a file is not bigger than allowed, before reading it.

    Args:
        size: Size of the file in bytes.
        filename: Name of the file, used in the error message.
        max_size_mb: Highest size accepted, in megabytes.

    Raises:
        UploadValidationError: If the file is bigger than max_size_mb.
    """
    if size > max_size_mb * BYTES_PER_MB:
        raise UploadValidationError(
            f"{filename}: the file is {size / BYTES_PER_MB:.1f} MB, "
            f"but the limit is {max_size_mb} MB."
        )


def check_tables(tables: dict[str, pd.DataFrame], max_rows: int = settings.max_table_rows) -> None:
    """Check that no table (CSV file or Excel sheet) has too many rows.

    Each row becomes one passage to index, so a very long table would take
    minutes to index on a CPU.

    Args:
        tables: {table name: table}, as returned by load_tables().
        max_rows: Highest number of rows accepted per table.

    Raises:
        UploadValidationError: If a table has more than max_rows rows.
    """
    for name, table in tables.items():
        if len(table) > max_rows:
            raise UploadValidationError(
                f"{name}: the table has {len(table):,} rows, but the limit is "
                f"{max_rows:,}. Please upload a smaller extract."
            )
