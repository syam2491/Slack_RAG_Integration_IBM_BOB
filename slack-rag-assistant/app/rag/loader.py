# app/rag/loader.py
from pathlib import Path
from typing import List

from langchain.schema import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader

from app.middleware.logging import get_logger

logger = get_logger(__name__)


def load_documents(documents_path: str) -> List[Document]:
    """
    Recursively load all supported documents from the given folder.

    Supported formats: .txt  .pdf  .md
    Metadata added: source (filename), category (parent folder), file_type, file_path.

    Args:
        documents_path: Path to the root documents folder.

    Returns:
        List of LangChain Document objects. Empty list if folder missing or empty.
    """
    documents_dir = Path(documents_path)
    if not documents_dir.exists():
        logger.error(f"Documents folder not found: {documents_path}")
        return []

    all_documents: List[Document] = []
    logger.info(f"Scanning documents folder: {documents_path}")

    # ── TXT files ─────────────────────────────────────────────
    txt_files = list(documents_dir.glob("**/*.txt"))
    logger.info(f"Found {len(txt_files)} TXT file(s)")
    for f in txt_files:
        try:
            docs: List[Document] = TextLoader(str(f), encoding="utf-8").load()
            for doc in docs:
                doc.metadata["source"] = f.name
                doc.metadata["category"] = f.parent.name
                doc.metadata["file_type"] = "txt"
                doc.metadata["file_path"] = str(f)
            all_documents.extend(docs)
            logger.info(f"  Loaded [{f.parent.name}] {f.name}")
        except Exception as e:
            logger.error(f"  Failed to load {f.name}: {e}")

    # ── PDF files ─────────────────────────────────────────────
    pdf_files = list(documents_dir.glob("**/*.pdf"))
    logger.info(f"Found {len(pdf_files)} PDF file(s)")
    for f in pdf_files:
        try:
            docs = PyPDFLoader(str(f)).load()
            for doc in docs:
                doc.metadata["source"] = f.name
                doc.metadata["category"] = f.parent.name
                doc.metadata["file_type"] = "pdf"
                doc.metadata["file_path"] = str(f)
            all_documents.extend(docs)
            logger.info(f"  Loaded [{f.parent.name}] {f.name} ({len(docs)} page(s))")
        except Exception as e:
            logger.error(f"  Failed to load {f.name}: {e}")

    # ── MD files ──────────────────────────────────────────────
    md_files = list(documents_dir.glob("**/*.md"))
    logger.info(f"Found {len(md_files)} MD file(s)")
    for f in md_files:
        try:
            docs = TextLoader(str(f), encoding="utf-8").load()
            for doc in docs:
                doc.metadata["source"] = f.name
                doc.metadata["category"] = f.parent.name
                doc.metadata["file_type"] = "md"
                doc.metadata["file_path"] = str(f)
            all_documents.extend(docs)
            logger.info(f"  Loaded [{f.parent.name}] {f.name}")
        except Exception as e:
            logger.error(f"  Failed to load {f.name}: {e}")

    logger.info(f"Total documents loaded: {len(all_documents)}")
    return all_documents
