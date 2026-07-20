"""
Final validation: import every module and rebuild vectorstore with new documents.
Run with:  python _test_final.py
"""
import logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

results = []

def check(name, condition, detail=""):
    status = "[PASS]" if condition else "[FAIL]"
    line = f"  {status} {name}"
    if detail:
        line += f"  => {detail}"
    print(line)
    results.append((name, condition))

print("\n=== MODULE IMPORTS ===")
try:
    from app.config import get_settings; check("app.config", True)
except Exception as e: check("app.config", False, str(e))

try:
    from app.middleware.logging import get_logger, RequestLoggingMiddleware; check("app.middleware.logging", True)
except Exception as e: check("app.middleware.logging", False, str(e))

try:
    from app.rag.embeddings import get_embeddings, test_embeddings; check("app.rag.embeddings", True)
except Exception as e: check("app.rag.embeddings", False, str(e))

try:
    from app.rag.loader import load_documents; check("app.rag.loader", True)
except Exception as e: check("app.rag.loader", False, str(e))

try:
    from app.rag.chunker import chunk_documents; check("app.rag.chunker", True)
except Exception as e: check("app.rag.chunker", False, str(e))

try:
    from app.rag.vectorstore import build_vectorstore, load_vectorstore, get_or_build_vectorstore; check("app.rag.vectorstore", True)
except Exception as e: check("app.rag.vectorstore", False, str(e))

try:
    from app.rag.retriever import get_relevant_chunks, format_context; check("app.rag.retriever", True)
except Exception as e: check("app.rag.retriever", False, str(e))

try:
    from app.rag.pipeline import initialize_rag, rebuild_rag, get_vectorstore; check("app.rag.pipeline", True)
except Exception as e: check("app.rag.pipeline", False, str(e))

try:
    from app.llm.prompts import RAG_PROMPT; check("app.llm.prompts", True)
except Exception as e: check("app.llm.prompts", False, str(e))

try:
    from app.llm.chain import get_llm, generate_answer; check("app.llm.chain", True)
except Exception as e: check("app.llm.chain", False, str(e))

try:
    from app.slack.events import create_slack_app; check("app.slack.events", True)
except Exception as e: check("app.slack.events", False, str(e))

try:
    from app.slack.socket_mode import start_socket_mode; check("app.slack.socket_mode", True)
except Exception as e: check("app.slack.socket_mode", False, str(e))

print("\n=== CONFIG ===")
s = get_settings()
check("GROQ_API_KEY loaded",     bool(s.groq_api_key))
check("no ibm_api_key field",    not hasattr(s, "ibm_api_key"))
check("vectorstore_path set",    s.vectorstore_path == "./vectorstore")

print("\n=== DOCUMENT LOADER (5 subfolders) ===")
docs = load_documents("./documents")
check("docs loaded",             len(docs) > 0,       f"{len(docs)} doc(s)")
check("category metadata set",   all("category" in d.metadata for d in docs))
check("source metadata set",     all("source"   in d.metadata for d in docs))

print("\n=== CHUNKER ===")
chunks = chunk_documents(docs)
check("chunks created",          len(chunks) > 0,     f"{len(chunks)} chunk(s)")
check("chunk metadata preserved", all("source" in c.metadata for c in chunks))

print("\n=== EMBEDDINGS ===")
check("test_embeddings()",       test_embeddings())

print("\n=== RAG PIPELINE (fresh build) ===")
vs = initialize_rag()
check("vectorstore built",       vs is not None)

print("\n=== PROMPT TEMPLATE ===")
rendered = RAG_PROMPT.format(context="ctx", question="q")
check("renders OK",              isinstance(rendered, str))
check("no chat tokens",          "<|system|>" not in rendered)
check("ANSWER: marker present",  "ANSWER:" in rendered)

print("\n=== LIVE GROQ ANSWERS ===")
questions = [
    "How do I reset my password?",
    "What is the annual leave policy?",
    "How do I submit an expense claim?",
    "What should I do on my first day?",
    "How is personal data protected?",
]
for q in questions:
    r = generate_answer(vs, q)
    ok = isinstance(r["answer"], str) and len(r["answer"]) > 10
    check(q[:50], ok, r["answer"][:100])

print("\n" + "="*56)
passed = sum(1 for _, ok in results if ok)
failed = sum(1 for _, ok in results if not ok)
print(f"RESULTS: {passed} passed / {failed} failed / {len(results)} total")
if failed:
    print("\nFAILED:")
    for name, ok in results:
        if not ok:
            print(f"  - {name}")
else:
    print("ALL TESTS PASSED")
print("="*56)
