"""
Test greeting detection and sources-suppression fix.
Run with:  python _test_greetings.py
"""
import logging
logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

from app.rag.pipeline import initialize_rag
from app.llm.chain import generate_answer
from app.slack.events import _is_greeting

print("\n=== TEST 1: Greeting detection ===")
greetings     = ["hi", "HI", "Hi!", "hello", "Hey", "good morning", "hey there"]
non_greetings = ["How do I reset my password?", "What is the leave policy?", "hi can you help me with VPN"]

all_ok = True
for g in greetings:
    ok = _is_greeting(g)
    status = "[PASS]" if ok else "[FAIL]"
    print(f"  {status} '{g}' => greeting={ok}")
    all_ok = all_ok and ok

for q in non_greetings:
    ok = not _is_greeting(q)
    status = "[PASS]" if ok else "[FAIL]"
    print(f"  {status} '{q}' => greeting={not ok}")
    all_ok = all_ok and ok

print(f"\n  Greeting detection: {'ALL PASS' if all_ok else 'SOME FAILED'}")

print("\n=== TEST 2: Sources suppressed on fallback answers ===")
vs = initialize_rag()

fallback_questions = [
    "What is the meaning of life?",
    "Tell me about quantum physics",
    "Who is the CEO of Apple?",
]
for q in fallback_questions:
    r = generate_answer(vs, q)
    has_fallback = "I don't have information" in r["answer"]
    no_sources   = r["sources"] == []
    ok = has_fallback and no_sources
    print(f"  {'[PASS]' if ok else '[FAIL]'} '{q[:45]}'")
    print(f"         answer  = {r['answer'][:80]}")
    print(f"         sources = {r['sources']}")

print("\n=== TEST 3: Real questions still return sources ===")
real_questions = [
    "How do I reset my password?",
    "What is the annual leave policy?",
    "How do I submit an expense?",
]
for q in real_questions:
    r = generate_answer(vs, q)
    has_answer  = "I don't have information" not in r["answer"]
    has_sources = len(r["sources"]) > 0
    ok = has_answer and has_sources
    print(f"  {'[PASS]' if ok else '[FAIL]'} '{q[:45]}'")
    print(f"         answer  = {r['answer'][:80]}")
    print(f"         sources = {r['sources']}")

print("\nDone.")
