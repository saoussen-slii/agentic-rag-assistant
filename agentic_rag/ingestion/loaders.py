"""Document loaders: turn uploaded files into LangChain Document objects.

Every loader receives the raw content of a file (bytes) and its name, because
Streamlit keeps uploaded files in memory rather than on disk. Every loader
returns a list of Document objects:

    Document(page_content="text...", metadata={"source": "policy.pdf", "page": 3})

The metadata is kept through the whole pipeline, so answers can cite their source.

Use load_document() as the single entry point: it picks the right loader.
"""

import csv
import zipfile
from collections.abc import Callable
from io import BytesIO, StringIO
from pathlib import PurePosixPath

import pandas as pd
from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PyPdfError

# Text encodings tried in order: UTF-8 (with or without BOM), then the
# Windows Western European encoding used by older Windows tools.
TEXT_ENCODINGS = ["utf-8-sig", "cp1252"]

# Separators accepted in CSV files: comma, semicolon (European Excel), tab, pipe.
CSV_SEPARATORS = ",;\t|"


class DocumentLoadError(Exception):
    """Raised when a file cannot be read. The message is safe to show to the user."""


def load_pdf(data: bytes, source: str) -> list[Document]:
    """Extract the text of a PDF file, one Document per page.

    Pages without extractable text (for example scanned images) are skipped.

    Args:
        data: Raw content of the PDF file.
        source: File name, stored in the metadata of each Document.

    Raises:
        DocumentLoadError: If the file is not a valid PDF, is password-protected,
            or contains no extractable text.
    """
    try:
        reader = PdfReader(BytesIO(data))
        # Some PDFs are encrypted with an empty password: they open without one.
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentLoadError(f"{source}: the PDF is password-protected.")

        documents = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": source, "page": page_number},
                    )
                )
    except PyPdfError as exc:
        raise DocumentLoadError(f"{source}: the file is not a valid PDF.") from exc

    if not documents:
        raise DocumentLoadError(
            f"{source}: no text found. The PDF may contain only scanned images."
        )
    return documents


def load_txt(data: bytes, source: str) -> list[Document]:
    """Read a plain text file as a single Document.

    The whole file becomes one Document; it is split into chunks later.

    Args:
        data: Raw content of the text file.
        source: File name, stored in the metadata of the Document.

    Raises:
        DocumentLoadError: If the file is binary, uses an unknown encoding,
            or is empty.
    """
    text = _decode_text(data, source)
    return [Document(page_content=text, metadata={"source": source})]


def load_csv(data: bytes, source: str) -> list[Document]:
    """Read a CSV file, one Document per row.

    The separator (comma, semicolon, tab or pipe) is detected automatically.

    Args:
        data: Raw content of the CSV file.
        source: File name, stored in the metadata of each Document.

    Raises:
        DocumentLoadError: If the file cannot be parsed or has no data rows.
    """
    documents = _table_to_documents(_read_csv(data, source), {"source": source})
    if not documents:
        raise DocumentLoadError(f"{source}: the file has no data rows.")
    return documents


def load_excel(data: bytes, source: str) -> list[Document]:
    """Read an Excel file (.xlsx), one Document per row, for every sheet.

    Args:
        data: Raw content of the Excel file.
        source: File name, stored in the metadata of each Document.

    Raises:
        DocumentLoadError: If the file is not a valid .xlsx file or has no data rows.
    """
    documents = []
    for sheet_name, table in _read_excel(data, source).items():
        documents.extend(_table_to_documents(table, {"source": source, "sheet": sheet_name}))
    if not documents:
        raise DocumentLoadError(f"{source}: the file has no data rows.")
    return documents


# --- Entry point ------------------------------------------------------------

# Which loader reads which file extension.
LOADERS: dict[str, Callable[[bytes, str], list[Document]]] = {
    ".pdf": load_pdf,
    ".txt": load_txt,
    ".csv": load_csv,
    ".xlsx": load_excel,
}

# Supported extensions without the leading dot, e.g. for the upload widget.
SUPPORTED_EXTENSIONS = [extension.lstrip(".") for extension in LOADERS]


def load_document(data: bytes, filename: str) -> list[Document]:
    """Load any supported file, choosing the loader from the file extension.

    This is the function the rest of the application should call.

    Args:
        data: Raw content of the file.
        filename: Name of the uploaded file, e.g. "report.PDF".

    Raises:
        DocumentLoadError: If the file type is not supported, the file is empty,
            or the matching loader cannot read it.
    """
    # Keep only the file name, never a folder path sent by the browser.
    # Backslashes are converted first so this works the same on Windows and Linux.
    source = PurePosixPath(filename.replace("\\", "/")).name
    extension = PurePosixPath(source).suffix.lower()

    loader = LOADERS.get(extension)
    if loader is None:
        supported = ", ".join(LOADERS)
        raise DocumentLoadError(
            f"{source}: unsupported file type '{extension or 'none'}'. Supported: {supported}."
        )
    if not data:
        raise DocumentLoadError(f"{source}: the file is empty.")

    return loader(data, source)


def load_tables(data: bytes, filename: str) -> dict[str, pd.DataFrame]:
    """Read the tables of a CSV or Excel file, for calculations with pandas.

    Returns:
        {table name: table}, e.g. {"sales.csv": ...} or {"report.xlsx, sheet Q1": ...}.
        An empty dict for other file types (PDF, TXT), which have no tables.

    Raises:
        DocumentLoadError: If the file cannot be read.
    """
    source = PurePosixPath(filename.replace("\\", "/")).name
    extension = PurePosixPath(source).suffix.lower()
    if extension == ".csv":
        return {source: _clean_table(_read_csv(data, source))}
    if extension == ".xlsx":
        return {
            f"{source}, sheet {sheet_name}": _clean_table(table)
            for sheet_name, table in _read_excel(data, source).items()
        }
    return {}


# --- Helpers ----------------------------------------------------------------


def _read_csv(data: bytes, source: str) -> pd.DataFrame:
    """Parse a CSV file into a table, detecting its separator."""
    text = _decode_text(data, source)
    try:
        return pd.read_csv(StringIO(text), sep=_detect_separator(text))
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise DocumentLoadError(f"{source}: the file is not a valid CSV file.") from exc


def _read_excel(data: bytes, source: str) -> dict[str, pd.DataFrame]:
    """Parse every sheet of an Excel file: {sheet name: table}."""
    try:
        # sheet_name=None reads every sheet.
        return pd.read_excel(BytesIO(data), sheet_name=None, engine="openpyxl")
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as exc:
        raise DocumentLoadError(f"{source}: the file is not a valid Excel (.xlsx) file.") from exc


def _clean_table(table: pd.DataFrame) -> pd.DataFrame:
    """Drop fully empty rows and columns, and use the best type for each column.

    convert_dtypes() keeps 1200 as "1200" instead of turning it into "1200.0".
    """
    table = table.dropna(how="all").dropna(axis=1, how="all").convert_dtypes()
    table.columns = [str(column).strip() for column in table.columns]
    return table


def _decode_text(data: bytes, source: str) -> str:
    """Turn raw bytes into text, trying each encoding of TEXT_ENCODINGS in order."""
    # A NUL byte never appears in real text: the file is binary (renamed).
    if b"\x00" in data:
        raise DocumentLoadError(f"{source}: the file is not a text file.")

    for encoding in TEXT_ENCODINGS:
        try:
            text = data.decode(encoding).strip()
            break
        except UnicodeDecodeError:
            continue
    else:
        # The loop ended without "break": no encoding worked.
        raise DocumentLoadError(f"{source}: unknown text encoding, please save it as UTF-8.")

    if not text:
        raise DocumentLoadError(f"{source}: the file is empty.")
    return text


def _detect_separator(text: str) -> str:
    """Guess the CSV separator from the first lines, among the usual ones.

    Falls back to a comma, for example when the file has a single column.
    """
    sample = "\n".join(text.splitlines()[:20])
    try:
        return csv.Sniffer().sniff(sample, delimiters=CSV_SEPARATORS).delimiter
    except csv.Error:
        return ","


def _table_to_documents(table: pd.DataFrame, metadata: dict) -> list[Document]:
    """Turn each row of a table into a readable sentence, one Document per row.

    Example: "Region: West | Year: 2024 | Sales: 1200"
    """
    documents = []
    for index, row in _clean_table(table).iterrows():
        cells = [
            f"{column}: {_format_value(value)}"
            for column, value in row.items()
            if not pd.isna(value)
        ]
        documents.append(
            Document(
                page_content=" | ".join(cells),
                # +2: row 1 is the header, and pandas counts from 0.
                # This matches the row number shown in Excel.
                metadata={**metadata, "row": int(index) + 2},
            )
        )
    return documents


def _format_value(value: object) -> str:
    """Format a cell value for display; dates without a time are shown as dates only."""
    if isinstance(value, pd.Timestamp) and value == value.normalize():
        return value.date().isoformat()
    return str(value).strip()
