"""
router.py — Phase 5: Agentic Routing Layer (now cache-aware)

This is the "agentic" part of the system: after trying to answer from the
knowledge base, the agent decides whether that answer is trustworthy, and
if not, autonomously falls back to a live web search instead of just
returning a bad or empty answer.

Phase 9 — Semantic Caching:
    Before ANY of that happens, route_and_answer() checks the semantic
    cache (semantic_cache.py, backed by Redis + RedisVL) for a previously
    answered, semantically similar question:

        User Query -> semantic_cache.check()
            HIT  -> return the cached answer immediately. The vector
                    store, cross-encoder, and Groq are never called —
                    this is a genuine full-pipeline bypass, not just a
                    skipped LLM call.
            MISS -> run the existing KB -> (search fallback) pipeline
                    exactly as before, then store the final answer in
                    the cache for next time.

    The cache fails open: if Redis is unreachable or disabled, check()
    always returns None and store() is a no-op, so the KB/search/LLM
    pipeline below is completely unaffected — this file's core logic is
    otherwise unchanged from the pre-caching version.

Decision signal used for KB vs. search:
    generator.py's system prompt instructs the LLM to output exactly
    INSUFFICIENT_CONTEXT when the retrieved chunks don't answer the
    question. That's the trigger checked here — no extra LLM call needed
    for the routing decision itself, which keeps this fast and cheap.

Usage:
    python router.py --query "What courses does the IT department offer?"
    python router.py --query "What is the weather in Chennai today?"   (forces search fallback)

Requires:
    GROQ_API_KEY in .env (see generator.py)
    Optional: REDIS_URL / SEMANTIC_CACHE_* in .env (see semantic_cache.py)
"""

import argparse
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor

from ddgs import DDGS

import generator
import semantic_cache
from exceptions import SearchFallbackError, VectorStoreError
from logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

# ---- Config -------------------------------------------------------------

SEARCH_RESULT_COUNT = 5
SEARCH_TIMEOUT = 5    # seconds per search engine; ddgs tries several, one after another
SEARCH_DEADLINE = 12  # seconds for all of them together
_search_threads = ThreadPoolExecutor(max_workers=8, thread_name_prefix="web-search")

# Search engines often refuse requests from cloud servers, and that looks the same
# as finding nothing, so this can't claim that the web doesn't have the answer.
NOT_FOUND_ANSWER = (
    "I couldn't find this in the department pages, and a web search didn't turn up an answer. "
    "Please try rephrasing your question, or contact the department: hodit@annauniv.edu, 044 2251 6020."
)


# ---- Core functions -------------------------------------------------------

def web_search(query: str, max_results: int = SEARCH_RESULT_COUNT) -> list[dict]:
    """
    Run a live DuckDuckGo search and return results shaped like the chunk
    dicts generator.py expects, so they can be fed into the same
    build_context_block() / generate_answer() functions unchanged.
    """
    logger.info(f"Falling back to live web search for: {query!r}")

    def search():
        with DDGS(timeout=SEARCH_TIMEOUT) as ddgs:
            return list(ddgs.text(query, max_results=max_results))

    running = _search_threads.submit(search)
    try:
        raw_results = running.result(timeout=SEARCH_DEADLINE)
    except Exception as e:
        running.cancel()  # if it was still waiting for a free thread
        # Don't crash the whole request over a search failure: the caller
        # (route_and_answer) logs it and handles the empty-results case.
        raise SearchFallbackError(query, repr(e)) from e

    # Reshape into the same format as vectorstore/reranker chunks, so
    # generator.build_context_block() can consume either interchangeably.
    search_chunks = []
    for r in raw_results:
        search_chunks.append({
            "chunk_id": r.get("href", ""),
            "text": r.get("body", ""),
            "source_url": r.get("href", ""),
            "source_title": r.get("title", "Web result"),
        })

    logger.info(f"Web search returned {len(search_chunks)} results")
    return search_chunks


GREETING_RE = re.compile(r"\s*(hi+|hello|hey|vanakkam|good (morning|afternoon|evening))[\s!.,]*", re.IGNORECASE)
THANKS_RE = re.compile(r"\s*(thanks?( you)?( so much)?|thank u|ok(ay)?|bye|got it|cool|great)[\s!.,]*", re.IGNORECASE)

# Signs that a message leans on the conversation. Only these cost an extra LLM
# call to rewrite; free-tier quotas are too small to do it for every message.
FOLLOW_UP_RE = re.compile(
    r"^\s*(and|also|but|so|then|what about|how about|why|more|explain|elaborate|tell me more|summari[sz]e)\b"
    r"|\b(he|she|him|her|his|hers|they|them|their|theirs|it|its|this|that|these|those|there|"
    r"above|same|former|latter|previous|other one|others)\b",
    re.IGNORECASE,
)


# Tamil, Hindi and the other Indian scripts. The search only understands English.
INDIAN_SCRIPT_RE = re.compile(r"[\u0900-\u0dff]")


def is_follow_up(question: str) -> bool:
    # "IT" is the department's name here, not a pronoun
    text = re.sub(r"\bIT\b|\bit (?=dept|department|students?|staff|faculty|courses?|labs?|hod)", "", question)
    return len(question.split()) <= 3 or bool(FOLLOW_UP_RE.search(text))


def _reply(answer: str, sources: list[str] = (), **flags) -> dict:
    return {
        "answer": answer,
        "sources": list(sources),
        "used_search": False,
        "kb_attempted": True,
        "cache_hit": False,
        **flags,
    }


class _Pending:
    """An answer being worked on right now."""

    def __init__(self):
        self.done = threading.Event()
        self.result = None  # stays None if the student left before it was finished


PENDING_TIMEOUT = 60  # seconds to wait for someone else's answer before working on our own
_pending: dict[str, _Pending] = {}
_pending_lock = threading.Lock()


def _share(key: str, answer):
    """
    Run answer(), unless the same question is being answered at this moment:
    then wait for that result. Without this, a class asked to try the chatbot
    together costs forty LLM calls instead of one, which is more than a free
    quota allows per minute.
    """
    while True:
        with _pending_lock:
            theirs = _pending.get(key)
            if theirs is None:
                ours = _pending[key] = _Pending()
        if theirs is None:
            try:
                ours.result = yield from answer()
                return ours.result
            finally:
                with _pending_lock:
                    del _pending[key]
                ours.done.set()

        yield {"type": "status", "text": "Searching department pages"}
        if not theirs.done.wait(PENDING_TIMEOUT):
            return (yield from answer())
        if theirs.result is not None:
            return {**theirs.result, "cache_hit": "error" not in theirs.result}


def _run(question: str, history: list[dict], ask_kb, ask_web):
    """
    The routing logic, shared by the plain and streaming entry points. A
    generator that yields progress events and returns the final result dict.
    ask_kb / ask_web are generators that yield answer text and return a
    generator.py result dict.
    """
    logger.info(f"Routing query: {question!r}")

    if GREETING_RE.fullmatch(question):
        return _reply(
            "Hi! Ask me anything about the Anna University IT department: courses, "
            "faculty, schedules, facilities or announcements.", kb_attempted=False)
    if THANKS_RE.fullmatch(question):
        return _reply("Happy to help! Ask me anything else about the department.", kb_attempted=False)

    if (history and is_follow_up(question)) or INDIAN_SCRIPT_RE.search(question):
        yield {"type": "status", "text": "Understanding your question"}
        standalone = generator.condense_question(question, history or [])
        if standalone is None:
            # Caching an unresolved "who is she?" would serve it to other students
            return (yield from _answer(question, ask_kb, ask_web, cacheable=False))
        question = standalone

    return (yield from _share(
        semantic_cache.normalize(question), lambda: _answer(question, ask_kb, ask_web)))


def _answer(question: str, ask_kb, ask_web, cacheable: bool = True):
    """Answer a standalone question: cache -> knowledge base -> web. A generator like _run()."""
    # ---- Step 0: semantic cache gate ----------------------------------
    # This check happens BEFORE any retrieval/reranking/LLM work, so a hit
    # is a genuine full-pipeline bypass, not just a skipped LLM call.
    cached = semantic_cache.check(question) if cacheable else None
    if cached is not None:
        return _reply(
            cached["answer"], cached["sources"],
            used_search=cached.get("used_search", False), kb_attempted=False, cache_hit=True,
        )

    try:
        # Step 1: try the knowledge base first
        yield {"type": "status", "text": "Searching department pages"}
        result = yield from _tokens(ask_kb(question))
        used_search = False

        # Step 2: KB wasn't enough -> fall back to live search
        if result["insufficient"]:
            logger.info("KB context was insufficient — routing to live web search")
            yield {"type": "reset"}  # drop anything shown before the model gave up
            yield {"type": "status", "text": "Not in the department pages, searching the web"}
            used_search = True
            try:
                search_chunks = web_search(_web_query(question))
            except SearchFallbackError as e:
                logger.error(f"Search fallback unavailable: {e}")
                search_chunks = []
            result = (yield from _tokens(ask_web(question, search_chunks))) if search_chunks else None

            if result is None or result["insufficient"]:
                # Both came up empty. Not cached: there's no useful answer here.
                yield {"type": "reset"}
                return _reply(NOT_FOUND_ANSWER, used_search=True, not_found=True)

        if result.get("error"):
            # Not cached — an outage shouldn't be served up as an "answer"
            return _reply(result["answer"], used_search=used_search,
                          error=result["error"], retry_after=result.get("retry_after"))

        if cacheable:
            semantic_cache.store(question, result["answer"], result["sources"], used_search=used_search)
        return _reply(result["answer"], result["sources"], used_search=used_search)

    except VectorStoreError as e:
        # Log the real error for debugging, but never show a stack trace
        # or crash to whoever is asking the question.
        logger.error(f"Pipeline error while answering {question!r}: {e}")
        return _reply("Sorry, something went wrong while processing your question. Please try again.", error=str(e))


def _tokens(answer):
    """Wrap a text generator's output in token events, passing its result through."""
    try:
        while True:
            try:
                text = next(answer)
            except StopIteration as stop:
                return stop.value
            yield {"type": "token", "text": text}
    finally:
        answer.close()  # the student left: stop the LLM call now, not at garbage collection


def _web_query(question: str) -> str:
    """Students rarely name the university; a web search needs it."""
    return question if re.search(r"anna univ", question, re.IGNORECASE) else f"{question} Anna University"


def route_and_answer(
    question: str, retrieve_k: int = 20, rerank_n: int = 8, history: list[dict] | None = None
) -> dict:
    """
    Answer a question: semantic cache -> knowledge base -> live web search.

    Returns:
        {
            "answer": str,
            "sources": list[str],
            "used_search": bool,
            "kb_attempted": bool,   # False when no retrieval was needed
            "cache_hit": bool,      # True if this answer came from the semantic cache
            "not_found": bool,      # only present if neither the KB nor the web had it
            "error": str,           # only present if something failed; "answer" then
                                    # says what to do, and "retry_after" when (or None)
        }
    """
    def ask_kb(q):
        return generator.answer_question(q, retrieve_k, rerank_n)
        yield  # makes this a generator, like the streaming version

    def ask_web(q, chunks):
        return generator.generate_answer(q, chunks)
        yield

    run = _run(question, history or [], ask_kb, ask_web)
    while True:
        try:
            next(run)
        except StopIteration as stop:
            return stop.value


def stream_and_answer(question: str, history: list[dict] | None = None):
    """
    Streaming version of route_and_answer(). Yields:
        {"type": "status", "text": ...}    what is happening now
        {"type": "token", "text": ...}     next piece of the answer
        {"type": "reset"}                  discard the tokens so far
        {"type": "done", "result": {...}}  final result, as route_and_answer()
    """
    result = yield from _run(
        question, history or [], generator.stream_answer_question, generator.stream_answer
    )
    yield {"type": "done", "result": result}


# ---- CLI -------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Test the full agentic routing pipeline")
    parser.add_argument("--query", type=str, required=True, help="Question to ask")
    args = parser.parse_args()

    result = route_and_answer(args.query)

    print(f"\nQuestion: {args.query}")
    print(f"Served from semantic cache: {result.get('cache_hit', False)}")
    print(f"Used live search fallback: {result['used_search']}\n")
    print(f"Answer:\n{result['answer']}\n")
    print(f"Sources: {result['sources']}")


if __name__ == "__main__":
    main()
