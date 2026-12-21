"""Shared test fixtures: small files built in memory, so the tests need no sample files."""

from collections.abc import Callable
from io import BytesIO

import pandas as pd
import pytest


def build_pdf(pages: list[str]) -> bytes:
    """Build a minimal valid PDF with one page per string (an empty string gives a blank page).

    Only plain ASCII text is supported, which is enough for tests.
    """
    page_count = len(pages)
    page_ids = [4 + 2 * i for i in range(page_count)]
    content_ids = [5 + 2 * i for i in range(page_count)]
    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)

    objects = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: f"<< /Type /Pages /Kids [{kids}] /Count {page_count} >>".encode(),
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }
    for text, page_id, content_id in zip(pages, page_ids, content_ids, strict=True):
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode() if text else b""
        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
        ).encode()
        objects[content_id] = (
            f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream"
        )

    # Write the objects, remembering where each one starts (the PDF index needs it).
    output = b"%PDF-1.4\n"
    offsets = {}
    for object_id in sorted(objects):
        offsets[object_id] = len(output)
        output += f"{object_id} 0 obj\n".encode() + objects[object_id] + b"\nendobj\n"

    index_start = len(output)
    size = max(objects) + 1
    output += f"xref\n0 {size}\n0000000000 65535 f \n".encode()
    for object_id in range(1, size):
        output += f"{offsets[object_id]:010d} 00000 n \n".encode()
    output += f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{index_start}\n%%EOF\n".encode()
    return output


def build_excel(sheets: dict[str, pd.DataFrame]) -> bytes:
    """Build an .xlsx file with one sheet per table."""
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, table in sheets.items():
            table.to_excel(writer, sheet_name=name, index=False)
    return buffer.getvalue()


@pytest.fixture
def make_pdf() -> Callable[[list[str]], bytes]:
    """Give tests a function that builds a PDF from a list of page texts."""
    return build_pdf


@pytest.fixture
def make_excel() -> Callable[[dict[str, pd.DataFrame]], bytes]:
    """Give tests a function that builds an Excel file from named tables."""
    return build_excel
