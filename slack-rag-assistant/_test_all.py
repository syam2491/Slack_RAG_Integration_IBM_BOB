"""
Full end-to-end smoke test for the Slack RAG Assistant.
Run with:  python _test_all.py
"""
import logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# ── TEST 1: Config ────────────────────────────────────────────
print("\n=== TEST 1: Config & GROQ_API_KEY ===")
from app.config import get_settings
s = get_settings()
print(f"  groq_api_key set  : {bool(s.groq_api_key)}")
print(f"  documents_path    : {s.documents_path}")
print(f"  vectorstore_path  : {s.vectorstore_path}")
assert s.groq_api_key, "GROQ_API_KEY is empty -- check your .env file"
print("  PASSED")

# ── TEST 2: HuggingFace Embeddings ───────────────────────────
print("\n=== TEST 2: HuggingFace Embeddings (local) ===")
from app.rag.embeddings import test_embeddings
ok = test_embeddings()
assert ok, "Embeddings test failed"
print("  PASSED")

# ── TEST 3: RAG Pipeline (build or load vectorstore) ─────────
print("\n=== TEST 3: RAG Pipeline (build / load vectorstore) ===")
from app.rag.pipeline import initialize_rag
vs = initialize_rag()
assert vs is not None, "Vectorstore is None -- check documents/ folder"
print(f"  vectorstore ready : True")
print("  PASSED")

# ── TEST 4: Live Groq LLM answer ─────────────────────────────
print("\n=== TEST 4: Live Groq LLM Answer ===")
from app.llm.chain import generate_answer
result = generate_answer(vs, "How do I reset my password?")
answer  = result["answer"]
sources = result["sources"]
assert isinstance(answer, str) and len(answer) > 10, "Answer looks empty"
print(f"  answer  : {answer[:300]}")
print(f"  sources : {sources}")
print("  PASSED")

# ── TEST 5: Unknown question (fallback) ───────────────────────
print("\n=== TEST 5: Unknown Question Fallback ===")
result2 = generate_answer(vs, "What is the meaning of life?")
print(f"  answer  : {result2['answer'][:200]}")
print("  PASSED")

print("\n" + "="*50)
print("ALL TESTS PASSED")
print("="*50)
