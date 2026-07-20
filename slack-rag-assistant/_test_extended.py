"""
Extended smoke tests for the Slack RAG Assistant.
Run with:  python _test_extended.py
"""
import logging
import os
import sys

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

PASS = "  [PASS]"
FAIL = "  [FAIL]"
results = []

def check(name, condition, detail=""):
    status = PASS if condition else FAIL
    msg = f"{status} {name}"
    if detail:
        msg += f"  =>  {detail}"
    print(msg)
    results.append((name, condition))

# ─────────────────────────────────────────────────────────────
print("\n=== TEST 1: Settings validation ===")
from app.config import get_settings
s = get_settings()
check("groq_api_key present",    bool(s.groq_api_key))
check("slack fields exist",      hasattr(s, "slack_bot_token"))
check("no ibm_api_key field",    not hasattr(s, "ibm_api_key"))
check("no watsonx field",        not hasattr(s, "watsonx_project_id"))
check("vectorstore_path set",    s.vectorstore_path == "./vectorstore")
check("documents_path set",      s.documents_path   == "./documents")
check("chunk_size default",      s.chunk_size       == 500)
check("chunk_overlap default",   s.chunk_overlap    == 50)
check("GROQ_API_KEY in environ", bool(os.environ.get("GROQ_API_KEY")),
      os.environ.get("GROQ_API_KEY", "")[:8] + "...")

# ─────────────────────────────────────────────────────────────
print("\n=== TEST 2: Document loader ===")
from app.rag.loader import load_documents
docs = load_documents("./documents")
check("docs loaded",              len(docs) > 0,        f"{len(docs)} doc(s)")
check("doc has page_content",     hasattr(docs[0], "page_content"))
check("doc has metadata",         hasattr(docs[0], "metadata"))
check("source metadata set",      "source" in docs[0].metadata,
      docs[0].metadata.get("source"))
check("file_type metadata set",   "file_type" in docs[0].metadata,
      docs[0].metadata.get("file_type"))
check("content non-empty",        len(docs[0].page_content) > 50)

# ─────────────────────────────────────────────────────────────
print("\n=== TEST 3: Chunker ===")
from app.rag.chunker import chunk_documents
chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=20)
check("chunks produced",          len(chunks) > 0,      f"{len(chunks)} chunk(s)")
check("each chunk <= 220 chars",  all(len(c.page_content) <= 220 for c in chunks))
check("source preserved",         all("source" in c.metadata for c in chunks))
check("empty docs returns []",    chunk_documents([]) == [])

# ─────────────────────────────────────────────────────────────
print("\n=== TEST 4: Embeddings ===")
from app.rag.embeddings import get_embeddings, test_embeddings
emb = get_embeddings()
v1 = emb.embed_query("reset password")
v2 = emb.embed_query("VPN setup guide")
v3 = emb.embed_query("reset password again")
check("vector is a list",         isinstance(v1, list))
check("vector length is 384",     len(v1) == 384,       f"len={len(v1)}")
check("all floats",               all(isinstance(x, float) for x in v1[:5]))
check("normalized (|v| ~= 1.0)",  abs(sum(x*x for x in v1)**0.5 - 1.0) < 0.01)
check("different queries differ", v1 != v2)
check("same query is similar",    sum(a*b for a,b in zip(v1,v3)) > 0.95,
      f"cosine={sum(a*b for a,b in zip(v1,v3)):.4f}")
check("test_embeddings() == True", test_embeddings())

# ─────────────────────────────────────────────────────────────
print("\n=== TEST 5: Vectorstore build & load ===")
from app.rag.vectorstore import build_vectorstore, load_vectorstore, get_or_build_vectorstore
from pathlib import Path
import tempfile, shutil

tmp_path = tempfile.mkdtemp()
try:
    std_chunks = chunk_documents(docs)
    vs_built = build_vectorstore(std_chunks, emb, tmp_path)
    check("build returns FAISS",  vs_built is not None)
    check("index.faiss on disk",  (Path(tmp_path) / "index.faiss").exists())
    check("index.pkl on disk",    (Path(tmp_path) / "index.pkl").exists())

    vs_loaded = load_vectorstore(emb, tmp_path)
    check("load returns FAISS",   vs_loaded is not None)

    results_q = vs_loaded.similarity_search("password reset", k=2)
    check("similarity search works", len(results_q) > 0, f"{len(results_q)} result(s)")

    vs_get = get_or_build_vectorstore(std_chunks, emb, tmp_path, force_rebuild=False)
    check("get_or_build (no rebuild)", vs_get is not None)

    vs_force = get_or_build_vectorstore(std_chunks, emb, tmp_path, force_rebuild=True)
    check("get_or_build (force)",  vs_force is not None)
finally:
    shutil.rmtree(tmp_path, ignore_errors=True)

# ─────────────────────────────────────────────────────────────
print("\n=== TEST 6: Retriever ===")
from app.rag.pipeline import initialize_rag
from app.rag.retriever import get_relevant_chunks, format_context

vs = initialize_rag()
check("pipeline ready",           vs is not None)

hits = get_relevant_chunks(vs, "How do I set up VPN?", k=3)
check("VPN query returns chunks", len(hits) > 0,       f"{len(hits)} chunk(s)")
check("chunks have content",      all(len(h.page_content) > 0 for h in hits))
check("chunks have source",       all("source" in h.metadata for h in hits))

ctx = format_context(hits)
check("context is a string",      isinstance(ctx, str))
check("context contains source",  "[Source:" in ctx)
check("context non-empty",        len(ctx) > 50,       f"{len(ctx)} chars")

empty_ctx = format_context([])
check("empty docs => fallback",   "No relevant information" in empty_ctx)

no_hits = get_relevant_chunks(vs, "", k=3)
check("empty query => []",        no_hits == [])

# ─────────────────────────────────────────────────────────────
print("\n=== TEST 7: Prompt template ===")
from app.llm.prompts import RAG_PROMPT
rendered = RAG_PROMPT.format(context="Some context here.", question="What is VPN?")
check("RAG_PROMPT renders",       isinstance(rendered, str))
check("context injected",         "Some context here." in rendered)
check("question injected",        "What is VPN?" in rendered)
check("has ANSWER: marker",       "ANSWER:" in rendered)
check("correct variables",        set(RAG_PROMPT.input_variables) == {"context", "question"})

# ─────────────────────────────────────────────────────────────
print("\n=== TEST 8: Multiple RAG questions ===")
from app.llm.chain import generate_answer

questions = [
    ("How do I set up VPN on Windows?",        True),
    ("What is the software approval process?", True),
    ("How do I configure company email?",      True),
    ("What is quantum physics?",               False),  # out of scope
]
for q, expect_sources in questions:
    r = generate_answer(vs, q)
    has_answer  = isinstance(r["answer"], str) and len(r["answer"]) > 5
    has_sources = len(r["sources"]) > 0
    check(f'Q: "{q[:45]}..."',
          has_answer,
          f'answer={r["answer"][:80]}  sources={r["sources"]}')

# ─────────────────────────────────────────────────────────────
print("\n" + "="*56)
passed = sum(1 for _, ok in results if ok)
failed = sum(1 for _, ok in results if not ok)
print(f"RESULTS: {passed} passed / {failed} failed / {len(results)} total")
if failed:
    print("\nFAILED TESTS:")
    for name, ok in results:
        if not ok:
            print(f"  - {name}")
    sys.exit(1)
else:
    print("ALL TESTS PASSED")
print("="*56)
