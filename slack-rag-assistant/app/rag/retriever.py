# app/rag/retriever.py
from typing import List

from langchain.schema import Document
from langchain_community.vectorstores.faiss import FAISS

from app.middleware.logging import get_logger

logger = get_logger(__name__)


def get_relevant_chunks(
    vectorstore: FAISS,
    query: str,
    k: int = 4,
) -> List[Document]:
    """
    Find the most relevant document chunks for a query using FAISS similarity search.

    Args:
        vectorstore: FAISS vectorstore instance.
        query:       User question string.
        k:           Number of top chunks to return.

    Returns:
        List of the most relevant Document chunks.
    """
    if not query or not query.strip():
        logger.warning("Empty query received — skipping retrieval")
        return []

    logger.info(f"Searching vectorstore for: {query}")
    try:
        docs: List[Document] = vectorstore.similarity_search(query=query, k=k)
        logger.info(f"Found {len(docs)} relevant chunks")
        for i, doc in enumerate(docs):
            source: str = doc.metadata.get("source", "unknown")
            category: str = doc.metadata.get("category", "")
            preview: str = doc.page_content[:80].replace("\n", " ")
            logger.info(f"  Chunk {i + 1} [{category}/{source}]: {preview}...")
        return docs
    except Exception as e:
        logger.error(f"Retrieval failed: {e}")
        return []


def format_context(docs: List[Document]) -> str:
    """
    Format retrieved document chunks into a single context string for the LLM.

    Args:
        docs: List of retrieved Document chunks.

    Returns:
        Formatted context string with source labels.
    """
    if not docs:
        return "No relevant information found."

    context_parts: List[str] = []
    for doc in docs:
        source: str = doc.metadata.get("source", "unknown")
        category: str = doc.metadata.get("category", "")
        header = f"[Category: {category} | Source: {source}]" if category else f"[Source: {source}]"
        context_parts.append(f"{header}\n{doc.page_content}")

    context = "\n\n---\n\n".join(context_parts)
    logger.info(f"Context formatted — {len(context)} characters")
    return context
