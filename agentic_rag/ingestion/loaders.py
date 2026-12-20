"""Document loaders: turn uploaded files into LangChain Document objects.

Every loader receives the raw content of a file (bytes) and its name, because
Streamlit keeps uploaded files in memory rather than on disk. Every loader
returns a list of Document objects:

    Document(page_content="text...", metadata={"source": "policy.pdf", "page": 3})

The metadata is kept through the whole pipeline, so answers can cite their source.
"""

from io import BytesIO

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PyPdfError

# Text encodings tried in order: UTF-8 (with or without BOM), then the
# Windows Western European encoding used by older Windows tools.
TEXT_ENCODINGS = ["utf-8-sig", "cp1252"]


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
    # A NUL byte never appears in real text: the file is binary (renamed to .txt).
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
    return [Document(page_content=text, metadata={"source": source})]
