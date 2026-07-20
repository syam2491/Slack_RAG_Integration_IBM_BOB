# app/rag/vectorstore.py
import logging
from pathlib import Path
from typing import Any, List, Optional

from langchain.schema import Document
from langchain_community.vectorstores.faiss import FAISS

logger = logging.getLogger(__name__)


def build_vectorstore(
    chunks: List[Document],
    embeddings: Any,
    vectorstore_path: str,
) -> FAISS:
    """
    Build a FAISS vectorstore from document chunks and persist it to disk.

    Args:
        chunks:           List of LangChain Document objects to embed.
        embeddings:       Any embeddings model compatible with FAISS.
        vectorstore_path: Directory path where the index will be saved.

    Returns:
        The newly built FAISS vectorstore.

    Raises:
        ValueError: If chunks list is empty.
    """
    if not chunks:
        raise ValueError("No chunks provided to build_vectorstore")

    logger.info(f"🔨 Building FAISS vectorstore from {len(chunks)} chunks...")
    vectorstore: FAISS = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings,
    )

    save_path = Path(vectorstore_path)
    save_path.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(save_path))
    logger.info(f"✅ Vectorstore saved to {vectorstore_path}")
    return vectorstore


def load_vectorstore(
    embeddings: Any,
    vectorstore_path: str,
) -> Optional[FAISS]:
    """
    Load an existing FAISS vectorstore from disk.

    Args:
        embeddings:       Embeddings model used to build the original index
                          (must produce vectors of the same dimension).
        vectorstore_path: Directory containing index.faiss and index.pkl.

    Returns:
        The loaded FAISS vectorstore, or None if the index does not exist.
    """
    save_path = Path(vectorstore_path)
    index_file = save_path / "index.faiss"

    if not index_file.exists():
        logger.warning(f"⚠️  No vectorstore found at {vectorstore_path}")
        return None

    logger.info(f"📂 Loading vectorstore from {vectorstore_path}...")
    vectorstore: FAISS = FAISS.load_local(
        str(save_path),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    logger.info("✅ Vectorstore loaded successfully")
    return vectorstore


def get_or_build_vectorstore(
    chunks: List[Document],
    embeddings: Any,
    vectorstore_path: str,
    force_rebuild: bool = False,
) -> FAISS:
    """
    Return an existing vectorstore from disk, or build and save a new one.

    Args:
        chunks:           Document chunks used when a build is required.
        embeddings:       Embeddings model compatible with FAISS.
        vectorstore_path: Directory where the index lives (or will be saved).
        force_rebuild:    When True, always rebuild even if an index exists.

    Returns:
        A ready-to-use FAISS vectorstore.
    """
    save_path = Path(vectorstore_path)
    index_file = save_path / "index.faiss"

    if index_file.exists() and not force_rebuild:
        logger.info("📂 Found existing vectorstore — loading from disk")
        loaded = load_vectorstore(embeddings, vectorstore_path)
        if loaded is not None:
            return loaded

    logger.info("🔨 Building new vectorstore...")
    return build_vectorstore(chunks, embeddings, vectorstore_path)
