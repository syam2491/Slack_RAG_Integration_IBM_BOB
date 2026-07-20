# app/llm/chain.py
import os
from typing import Dict, List

from langchain.schema import Document
from langchain_community.vectorstores.faiss import FAISS
from langchain_groq import ChatGroq

from app.llm.prompts import RAG_PROMPT
from app.middleware.logging import get_logger
from app.rag.retriever import format_context, get_relevant_chunks

logger = get_logger(__name__)


def get_llm() -> ChatGroq:
    """
    Create a ChatGroq LLM client using llama-3.3-70b-versatile.

    Reads GROQ_API_KEY from os.environ (set by config.model_post_init).

    Returns:
        ChatGroq instance ready for inference.

    Raises:
        ValueError: If GROQ_API_KEY is not set.
    """
    api_key: str = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in environment")

    logger.info("Initializing Groq LLM (llama-3.3-70b-versatile)...")
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        groq_api_key=api_key,
        temperature=0.3,
        max_tokens=1024,
    )
    logger.info("Groq LLM ready")
    return llm


def generate_answer(
    vectorstore: FAISS,
    question: str,
) -> Dict[str, object]:
    """
    Full RAG pipeline: retrieve -> format -> prompt -> LLM -> return.

    Args:
        vectorstore: FAISS index containing embedded document chunks.
        question:    The user's natural-language question.

    Returns:
        dict with keys:
            "answer"  (str)       - LLM-generated answer.
            "sources" (List[str]) - deduplicated source file names.
    """
    logger.info(f"Generating answer for: {question}")

    # Step 1: Retrieve relevant chunks
    relevant_docs: List[Document] = get_relevant_chunks(
        vectorstore=vectorstore,
        query=question,
        k=4,
    )
    if not relevant_docs:
        return {
            "answer": "I don't have information about that in my knowledge base.",
            "sources": [],
        }

    # Step 2: Format context
    context: str = format_context(relevant_docs)

    # Step 3: Build RAG prompt
    prompt: str = RAG_PROMPT.format(context=context, question=question)

    # Step 4: Invoke LLM
    logger.info("Sending to Groq LLM...")
    answer: str = "Sorry, I encountered an error. Please try again."
    try:
        llm = get_llm()
        response = llm.invoke(prompt)
        answer = str(response.content)
        logger.info(f"Answer generated — {len(answer)} characters")
    except Exception as e:
        logger.error(f"LLM error: {e}")

    # Step 5: Extract sources — only attach when the LLM actually used the context
    fallback = "I don't have information about that in my knowledge base."
    if fallback.lower() in answer.lower():
        return {"answer": answer, "sources": []}

    sources: List[str] = list(
        {doc.metadata.get("source", "unknown") for doc in relevant_docs}
    )

    return {"answer": answer, "sources": sources}
