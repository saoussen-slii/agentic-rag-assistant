"""Tests for the document loaders (agentic_rag/ingestion/loaders.py)."""

from io import BytesIO

import pandas as pd
import pytest
from pypdf import PdfWriter

from agentic_rag.ingestion.loaders import (
    SUPPORTED_EXTENSIONS,
    DocumentLoadError,
    load_csv,
    load_document,
    load_excel,
    load_pdf,
    load_tables,
    load_txt,
)

# --- PDF --------------------------------------------------------------------


def test_pdf_gives_one_document_per_page(make_pdf):
    documents = load_pdf(make_pdf(["Paid leave is 25 days.", "Remote work is allowed."]), "hr.pdf")

    assert [d.page_content for d in documents] == [
        "Paid leave is 25 days.",
        "Remote work is allowed.",
    ]
    assert [d.metadata for d in documents] == [
        {"source": "hr.pdf", "page": 1},
        {"source": "hr.pdf", "page": 2},
    ]


def test_pdf_skips_blank_pages_but_keeps_real_page_numbers(make_pdf):
    documents = load_pdf(make_pdf(["First page.", "", "Third page."]), "hr.pdf")

    assert [d.metadata["page"] for d in documents] == [1, 3]


def test_pdf_without_any_text_is_rejected(make_pdf):
    with pytest.raises(DocumentLoadError, match="no text found"):
        load_pdf(make_pdf(["", ""]), "scan.pdf")


def test_invalid_pdf_is_rejected():
    with pytest.raises(DocumentLoadError, match="not a valid PDF"):
        load_pdf(b"this is not a pdf", "fake.pdf")


def test_password_protected_pdf_is_rejected():
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.encrypt("secret", algorithm="RC4-128")
    buffer = BytesIO()
    writer.write(buffer)

    with pytest.raises(DocumentLoadError, match="password-protected"):
        load_pdf(buffer.getvalue(), "locked.pdf")


# --- TXT --------------------------------------------------------------------


@pytest.mark.parametrize(
    "data",
    [
        "Café policy.".encode(),  # UTF-8
        "Café policy.".encode("utf-8-sig"),  # UTF-8 with BOM
        "Café policy.".encode("cp1252"),  # Older Windows encoding
    ],
    ids=["utf-8", "utf-8-bom", "cp1252"],
)
def test_txt_supports_common_encodings(data):
    documents = load_txt(data, "notes.txt")

    assert len(documents) == 1
    assert documents[0].page_content == "Café policy."
    assert documents[0].metadata == {"source": "notes.txt"}


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"PK\x03\x04\x00binary", "not a text file"),
        (b"\x81\x8d\x8f\x90\x9d", "unknown text encoding"),
        (b"   \n\t ", "empty"),
    ],
    ids=["binary", "unknown-encoding", "whitespace-only"],
)
def test_txt_rejects_invalid_content(data, message):
    with pytest.raises(DocumentLoadError, match=message):
        load_txt(data, "notes.txt")


# --- CSV --------------------------------------------------------------------


def test_csv_turns_each_row_into_a_sentence():
    documents = load_csv(b"Region,Year,Sales\nWest,2024,1200\nEast,2024,950\n", "sales.csv")

    assert [d.page_content for d in documents] == [
        "Region: West | Year: 2024 | Sales: 1200",
        "Region: East | Year: 2024 | Sales: 950",
    ]
    # Row numbers match Excel: row 1 is the header.
    assert [d.metadata for d in documents] == [
        {"source": "sales.csv", "row": 2},
        {"source": "sales.csv", "row": 3},
    ]


@pytest.mark.parametrize(
    "separator", [",", ";", "\t", "|"], ids=["comma", "semicolon", "tab", "pipe"]
)
def test_csv_detects_the_separator(separator):
    data = f"City{separator}People\nParis{separator}2100000\n".encode()

    documents = load_csv(data, "cities.csv")

    assert documents[0].page_content == "City: Paris | People: 2100000"


def test_csv_with_a_single_column():
    documents = load_csv(b"Name\nAlice\nBob\n", "names.csv")

    assert [d.page_content for d in documents] == ["Name: Alice", "Name: Bob"]


def test_csv_skips_empty_cells_and_empty_rows():
    documents = load_csv(b"Item,Qty\nPen,\n,\nBook,3\n", "stock.csv")

    assert [d.page_content for d in documents] == ["Item: Pen", "Item: Book | Qty: 3"]
    assert [d.metadata["row"] for d in documents] == [2, 4]


def test_csv_keeps_quoted_commas_in_one_value():
    documents = load_csv(b'Name,Note\nAlice,"Good, fast"\n', "notes.csv")

    assert documents[0].page_content == "Name: Alice | Note: Good, fast"


def test_csv_with_only_a_header_is_rejected():
    with pytest.raises(DocumentLoadError, match="no data rows"):
        load_csv(b"Region,Year,Sales\n", "empty.csv")


# --- Excel ------------------------------------------------------------------


def test_excel_reads_every_sheet(make_excel):
    data = make_excel(
        {
            "Catalog": pd.DataFrame(
                {"Product": ["Laptop"], "Launch": [pd.Timestamp("2024-03-01")]}
            ),
            "Revenue": pd.DataFrame({"Quarter": ["Q1", "Q2"], "Revenue": [120000, 135000]}),
        }
    )

    documents = load_excel(data, "company.xlsx")

    assert [d.page_content for d in documents] == [
        "Product: Laptop | Launch: 2024-03-01",
        "Quarter: Q1 | Revenue: 120000",
        "Quarter: Q2 | Revenue: 135000",
    ]
    assert documents[1].metadata == {"source": "company.xlsx", "sheet": "Revenue", "row": 2}


def test_excel_with_no_data_is_rejected(make_excel):
    with pytest.raises(DocumentLoadError, match="no data rows"):
        load_excel(make_excel({"Empty": pd.DataFrame()}), "empty.xlsx")


def test_invalid_excel_is_rejected():
    with pytest.raises(DocumentLoadError, match="not a valid Excel"):
        load_excel(b"not an excel file", "fake.xlsx")


# --- load_document (dispatcher) ---------------------------------------------


def test_supported_extensions():
    assert SUPPORTED_EXTENSIONS == ["pdf", "txt", "csv", "xlsx"]


@pytest.mark.parametrize("filename", ["report.pdf", "REPORT.PDF"])
def test_dispatcher_routes_pdf_files(make_pdf, filename):
    documents = load_document(make_pdf(["Hello"]), filename)

    assert documents[0].metadata == {"source": filename, "page": 1}


def test_dispatcher_routes_other_formats(make_excel):
    assert load_document(b"Hello", "notes.txt")[0].page_content == "Hello"
    assert load_document(b"a,b\n1,2\n", "data.csv")[0].page_content == "a: 1 | b: 2"
    excel = make_excel({"Sheet1": pd.DataFrame({"A": [1]})})
    assert load_document(excel, "book.xlsx")[0].page_content == "A: 1"


@pytest.mark.parametrize(
    "filename",
    [r"C:\Users\someone\secret\notes.txt", "/home/someone/notes.txt"],
    ids=["windows-path", "linux-path"],
)
def test_dispatcher_keeps_only_the_file_name(filename):
    documents = load_document(b"Hello", filename)

    assert documents[0].metadata["source"] == "notes.txt"


@pytest.mark.parametrize("filename", ["setup.exe", "old.xls", "README", "report.pdf.exe"])
def test_dispatcher_rejects_unsupported_files(filename):
    with pytest.raises(DocumentLoadError, match="unsupported file type"):
        load_document(b"content", filename)


def test_dispatcher_rejects_empty_files():
    with pytest.raises(DocumentLoadError, match="empty"):
        load_document(b"", "empty.pdf")


# --- Tables (for the table statistics tool) ---------------------------------


def test_load_tables_reads_a_csv_as_one_clean_table():
    tables = load_tables(b"Region; Sales \nWest;1200\n;\nEast;950\n", "sales.csv")

    table = tables["sales.csv"]
    assert list(table.columns) == ["Region", "Sales"]  # header spaces removed
    assert table["Sales"].tolist() == [1200, 950]  # empty row dropped


def test_load_tables_reads_every_excel_sheet(make_excel):
    excel = make_excel({"Q1": pd.DataFrame({"A": [1]}), "Q2": pd.DataFrame({"B": [2]})})

    tables = load_tables(excel, "book.xlsx")

    assert list(tables) == ["book.xlsx, sheet Q1", "book.xlsx, sheet Q2"]


def test_load_tables_returns_nothing_for_text_files():
    assert load_tables(b"Hello", "notes.txt") == {}
