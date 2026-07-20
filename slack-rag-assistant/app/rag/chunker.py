# app/rag/chunker.py
from typing import List

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

from app.middleware.logging import get_logger

logger = get_logger(__name__)


def chunk_documents(
    documents: List[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[Document]:
    """
    Split documents into smaller overlapping chunks for embedding.

    Args:
        documents:     List of LangChain Document objects to split.
        chunk_size:    Maximum character length of each chunk.
        chunk_overlap: Number of characters to overlap between chunks.

    Returns:
        List of chunked Document objects with metadata preserved.
    """
    if not documents:
        logger.warning("No documents provided to chunk_documents")
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks: List[Document] = splitter.split_documents(documents)
    logger.info(f"Created {len(chunks)} chunks from {len(documents)} document(s)")
    if chunks:
        logger.info(f"Sample chunk: {chunks[0].page_content[:100]}...")
    return chunks
