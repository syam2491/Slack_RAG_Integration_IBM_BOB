# app/rag/embeddings.py
import logging

from langchain_community.embeddings import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)


def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Create a local HuggingFace embeddings model (all-MiniLM-L6-v2).

    Runs entirely on CPU — no API key required.
    The model is downloaded from HuggingFace Hub on first use and cached
    in ~/.cache/huggingface/ for all subsequent calls.

    Returns:
        HuggingFaceEmbeddings instance ready for use with FAISS.
    """
    logger.info("🔢 Initializing HuggingFace embeddings...")
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        logger.info("✅ HuggingFace embeddings ready")
        logger.info("   Model : all-MiniLM-L6-v2  |  Device : cpu")
        return embeddings
    except Exception as e:
        logger.error(f"❌ Failed to initialize HuggingFace embeddings: {e}")
        raise


def test_embeddings() -> bool:
    """
    Smoke-test the embeddings model by embedding a short sentence.

    Returns:
        True if the test passes, False otherwise.
    """
    try:
        embeddings = get_embeddings()
        vector = embeddings.embed_query("This is a test sentence.")
        logger.info(f"✅ Embeddings test passed — vector length: {len(vector)}")
        return True
    except Exception as e:
        logger.error(f"❌ Embeddings test failed: {e}")
        return False
