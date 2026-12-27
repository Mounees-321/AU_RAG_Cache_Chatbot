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

from ddgs import DDGS

import generator
import semantic_cache
from exceptions import SearchFallbackError, VectorStoreError
from logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

# ---- Config -------------------------------------------------------------

SEARCH_RESULT_COUNT = 5
SEARCH_TIMEOUT = 10  # seconds

NOT_FOUND_ANSWER = (
    "I couldn't find this in the department pages or on the web. Please try "
    "rephrasing your question, or contact the department office."
)


# ---- Core functions -------------------------------------------------------

def web_search(query: str, max_results: int = SEARCH_RESULT_COUNT) -> list[dict]:
    """
    Run a live DuckDuckGo search and return results shaped like the chunk
    dicts generator.py expects, so they can be fed into the same
    build_context_block() / generate_answer() functions unchanged.
    """
    logger.info(f"Falling back to live web search for: {query!r}")

    try:
        with DDGS(timeout=SEARCH_TIMEOUT) as ddgs:
            raw_results = list(ddgs.text(query, max_results=max_results))
    except Exception as e:
        # Don't crash the whole request over a search failure — log it and
        # let the caller (route_and_answer) handle the empty-results case.
        logger.error(f"Web search failed: {e}")
        raise SearchFallbackError(query, str(e)) from e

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

    cacheable = True
    if history and is_follow_up(question):
        yield {"type": "status", "text": "Understanding your follow-up"}
        standalone = generator.condense_question(question, history)
        # Caching an unresolved "who is she?" would serve it to other students
        cacheable = standalone is not None
        question = standalone or question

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
            return _reply(result["answer"], used_search=used_search, error=result["error"])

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
    while True:
        try:
            text = next(answer)
        except StopIteration as stop:
            return stop.value
        yield {"type": "token", "text": text}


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
            "error": str,           # only present if something failed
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
