"""Text chunker: split loaded documents into small, overlapping chunks.

An LLM can only read a limited amount of text at once, and a search works
better on short passages than on whole documents. Each chunk keeps the
metadata of its document (source, page, sheet, row) and gains two fields:

    start_index: position of the chunk's first character in its document
    chunk: number of the chunk within its document (starting at 1)
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from agentic_rag.config import settings

# Where the text is preferably cut, from best to worst: between paragraphs,
# between lines, between sentences, between words, and as a last resort anywhere.
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def split_documents(
    documents: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Split documents into chunks of at most chunk_size characters.

    Args:
        documents: Documents returned by the loaders.
        chunk_size: Maximum characters per chunk. Defaults to settings.chunk_size.
        chunk_overlap: Characters shared by two consecutive chunks, so an idea cut
            at a chunk boundary is still complete in one of them.
            Defaults to settings.chunk_overlap.

    Returns:
        The chunks, in the same order as the input documents.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap if chunk_overlap is not None else settings.chunk_overlap,
        separators=SEPARATORS,
        add_start_index=True,
    )

    chunks = []
    for document in documents:
        # Split one document at a time, so chunk numbers restart for each document.
        for number, chunk in enumerate(splitter.split_documents([document]), start=1):
            chunk.metadata["chunk"] = number
            chunks.append(chunk)
    return chunks
