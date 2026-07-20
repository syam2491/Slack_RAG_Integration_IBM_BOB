# app/rag/pipeline.py
"""
RAG pipeline singleton.

Provides:
  initialize_rag()  — call once at startup; loads existing index or builds fresh.
  rebuild_rag()     — force a full re-index after adding new documents.
  get_vectorstore() — return the live FAISS instance (or None if not ready).
"""
import logging
from pathlib import Path
from typing import Optional

from langchain_community.vectorstores.faiss import FAISS

from app.config import get_settings
from app.rag.chunker import chunk_documents
from app.rag.embeddings import get_embeddings
from app.rag.loader import load_documents
from app.rag.vectorstore import get_or_build_vectorstore

logger = logging.getLogger(__name__)

# Module-level singleton — shared across the whole process.
_vectorstore: Optional[FAISS] = None


def get_vectorstore() -> Optional[FAISS]:
    """Return the current vectorstore, or None if not initialised."""
    return _vectorstore


def initialize_rag() -> Optional[FAISS]:
    """
    Load or build the FAISS vectorstore on startup.

    Steps:
        1. Initialise the HuggingFace embeddings model.
        2. Check if index.faiss already exists on disk.
        3. If it exists, load it — skip document processing.
        4. If not, load documents → chunk → embed → build & save index.

    Returns:
        The ready FAISS vectorstore, or None if no documents were found.
    """
    global _vectorstore
    settings = get_settings()

    logger.info("=" * 50)
    logger.info("🔄 Initializing RAG pipeline...")
    logger.info("=" * 50)

    # ── Step 1: Init embeddings model ────────────────────────────
    embeddings = get_embeddings()

    # ── Step 2: Check if index already exists on disk ────────────
    index_file = Path(settings.vectorstore_path) / "index.faiss"

    if index_file.exists():
        # ── Step 3: Load from disk ────────────────────────────────
        logger.info("📂 Found existing vectorstore on disk — loading...")
        from app.rag.vectorstore import load_vectorstore
        _vectorstore = load_vectorstore(
            embeddings=embeddings,
            vectorstore_path=settings.vectorstore_path,
        )
        logger.info("✅ RAG pipeline ready")
        return _vectorstore

    # ── Step 4: Build from documents ─────────────────────────────
    logger.info("📄 Loading documents...")
    documents = load_documents(settings.documents_path)
    if not documents:
        logger.warning("⚠️  No documents found — vectorstore not built")
        _vectorstore = None
        return None
    logger.info(f"✅ {len(documents)} document(s) loaded")

    logger.info("✂️  Creating chunks...")
    chunks = chunk_documents(
        documents=documents,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    logger.info(f"✅ {len(chunks)} chunk(s) created")

    _vectorstore = get_or_build_vectorstore(
        chunks=chunks,
        embeddings=embeddings,
        vectorstore_path=settings.vectorstore_path,
        force_rebuild=False,
    )
    logger.info("✅ RAG pipeline ready")
    return _vectorstore


def rebuild_rag() -> Optional[FAISS]:
    """
    Force a complete re-index from documents on disk.

    Useful after adding, updating, or removing files in the documents folder.

    Returns:
        The freshly built FAISS vectorstore, or None if no documents exist.
    """
    global _vectorstore
    settings = get_settings()

    logger.info("🔄 Rebuilding RAG pipeline (force)...")

    embeddings = get_embeddings()

    logger.info("📄 Loading documents...")
    documents = load_documents(settings.documents_path)
    if not documents:
        logger.warning("⚠️  No documents found — vectorstore not built")
        _vectorstore = None
        return None
    logger.info(f"✅ {len(documents)} document(s) loaded")

    logger.info("✂️  Creating chunks...")
    chunks = chunk_documents(
        documents=documents,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    logger.info(f"✅ {len(chunks)} chunk(s) created")

    _vectorstore = get_or_build_vectorstore(
        chunks=chunks,
        embeddings=embeddings,
        vectorstore_path=settings.vectorstore_path,
        force_rebuild=True,
    )
    logger.info("✅ RAG pipeline rebuilt successfully")
    return _vectorstore
