"""
semantic_cache.py — Semantic Caching Layer (Redis + RedisVL)

This module sits IN FRONT of the RAG pipeline (retrieval -> rerank ->
generation). router.py calls check() before doing any retrieval work at
all, and store() after a fresh answer has been produced.

Flow this module enables:

    User Query -> semantic_cache.check()
        Cache HIT  -> return cached answer immediately.
                      Vector store, cross-encoder, and the LLM are never
                      touched -> zero retrieval cost, zero LLM cost.
        Cache MISS -> caller runs the normal RAG + LLM pipeline, then
                      calls semantic_cache.store() to save the answer for
                      the next semantically-similar question.

Design goals:
    - Fail open, always. If Redis is unreachable, misconfigured, or not
      installed, an in-process cache takes over; if that is turned off too,
      every check() returns None (a "miss") and every store() is a no-op. Callers never need to special-case
      "is the cache up?" — they just call check()/store() and get a
      well-defined result either way.
    - No hard-coded secrets or endpoints. Every tunable (Redis connection
      string, similarity threshold, TTL, cache name, on/off switch) comes
      from environment variables, loaded via python-dotenv from a local
      .env file (see .env.example).
    - Reuse infrastructure already in the project. The embedding model
      used for the cache's vector similarity is the same instance that
      retrieval uses (embeddings.py), so it is only loaded once.

Env vars (see .env.example for a documented template):
    REDIS_URL                    default: redis://localhost:6379
    SEMANTIC_CACHE_ENABLED       default: true   (set to "false" to disable
                                                   the cache entirely, e.g.
                                                   for local debugging)
    SEMANTIC_CACHE_THRESHOLD     default: 0.15   (cosine distance cutoff —
                                                   LOWER = stricter match;
                                                   0 = exact only, ~0.2-0.3
                                                   = loosely similar)
    SEMANTIC_CACHE_TTL_SECONDS   default: 86400  (24h — how long a cached
                                                   answer stays valid)
    SEMANTIC_CACHE_WEB_TTL_SECONDS  default: 3600 (same, for web-search answers)
    SEMANTIC_CACHE_MEMORY_FALLBACK  default: true (cache in memory without Redis)
    SEMANTIC_CACHE_NAME          default: au_it_rag_cache (Redis index name)
"""

import logging
import math
import os
import re
import threading
import time

from dotenv import load_dotenv

from embeddings import embed_query, expand_abbreviations

load_dotenv()
logger = logging.getLogger(__name__)

# ---- Config (all overridable via .env / real env vars) --------------------

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

_enabled_raw = os.getenv("SEMANTIC_CACHE_ENABLED", "true").strip().lower()
CACHE_ENABLED = _enabled_raw not in ("false", "0", "no", "off")

DISTANCE_THRESHOLD = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.15"))
TTL_SECONDS = int(os.getenv("SEMANTIC_CACHE_TTL_SECONDS", str(24 * 60 * 60)))
CACHE_NAME = os.getenv("SEMANTIC_CACHE_NAME", "au_it_rag_cache")

# Web answers go stale much faster than department pages
WEB_TTL_SECONDS = int(os.getenv("SEMANTIC_CACHE_WEB_TTL_SECONDS", str(60 * 60)))

# Without Redis, cache in process memory instead of not caching at all
MEMORY_FALLBACK = os.getenv("SEMANTIC_CACHE_MEMORY_FALLBACK", "true").strip().lower() not in ("false", "0", "no", "off")

# ---- Lazy, fail-open initialization ---------------------------------------
# We don't connect to Redis at import time: importing this module must
# never crash the app just because Redis happens to be down. Connection is
# attempted once, lazily, on first use.

_cache = None          # redisvl SemanticCache or MemoryCache, once initialized
_backend = None        # "redis" or "memory"
_init_lock = threading.Lock()
_init_attempted = False
_available = False     # True once a cache backend is ready

def _normalize(question: str) -> str:
    """
    Strip incidental formatting differences (whitespace, casing, trailing
    punctuation) before embedding, so the cache's distance calculation is
    spent on real wording differences, not "?" vs "" or a trailing newline.
    """
    return expand_abbreviations(question.strip().rstrip("?.! \n\t").lower())


# Embeddings barely separate questions that differ only in a detail:
# "syllabus for semester 3" vs "semester 4" are 0.04 apart, well inside any
# usable threshold. So a hit must also agree on numbers, codes and these words.
_NUMBER_WORDS = {
    word: str(value)
    for value, words in enumerate(
        ["first one i", "second two ii", "third three iii", "fourth four iv", "fifth five v",
         "sixth six vi", "seventh seven vii", "eighth eight viii"], 1)
    for word in words.split()
    if word != "i"  # far more often the pronoun
}
_CONTRASTS = set(
    "undergraduate postgraduate btech mtech mca mba msc phd bachelor master ceg mit act sap "
    "odd even min minimum max maximum highest lowest first last next previous latest today tomorrow "
    "yesterday not non without male female boys girls full part internal external theory lab "
    "professor associate assistant start end open close opening closing arrears".split()
)


def _key_details(text: str) -> set[str]:
    text = re.sub(r"\b([bm])\.?\s?(tech|sc)\b", r"\1\2", text.lower()).replace("ph.d", "phd")
    details = set()
    for token in re.findall(r"[a-z0-9]+", text):
        token = re.sub(r"^(\d+)(st|nd|rd|th)$", r"\1", token)
        if token in _NUMBER_WORDS:
            details.add(_NUMBER_WORDS[token])
        elif token in _CONTRASTS or any(ch.isdigit() for ch in token):
            details.add(token)
        elif token.endswith("s") and token[:-1] in _CONTRASTS:
            details.add(token[:-1])
    return details


class MemoryCache:
    """
    In-process stand-in with the same interface as redisvl's SemanticCache,
    used when Redis isn't available. Lost on restart, not shared between
    processes — but it still saves LLM calls on a single free instance.
    """

    MAX_ENTRIES = 1000

    def __init__(self, embed, distance_threshold: float):
        self._embed = embed
        self._threshold = distance_threshold
        self._ttl = None
        self._entries: dict[str, dict] = {}
        self._lock = threading.Lock()

    def set_ttl(self, seconds: int) -> None:
        self._ttl = seconds

    def _vector(self, text: str) -> list[float]:
        vector = self._embed(text)
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]

    def store(self, prompt: str, response: str, metadata: dict | None = None, ttl: int | None = None) -> None:
        entry = {
            "prompt": prompt,
            "response": response,
            "metadata": metadata or {},
            "vector": self._vector(prompt),
            "expires": time.time() + (ttl or self._ttl or float("inf")),
        }
        with self._lock:
            self._entries.pop(prompt, None)
            self._entries[prompt] = entry
            while len(self._entries) > self.MAX_ENTRIES:
                del self._entries[next(iter(self._entries))]  # oldest first

    def check(self, prompt: str, num_results: int = 1) -> list[dict]:
        now = time.time()
        with self._lock:
            self._entries = {k: e for k, e in self._entries.items() if e["expires"] > now}
            entries = list(self._entries.values())
        if not entries:
            return []
        vector = self._vector(prompt)
        matches = []
        for entry in entries:
            distance = 1 - sum(a * b for a, b in zip(vector, entry["vector"]))
            if distance <= self._threshold:
                matches.append({**entry, "vector_distance": distance})
        return sorted(matches, key=lambda m: m["vector_distance"])[:num_results]

    def clear(self) -> None:
        with self._lock:
            self._entries = {}


def _connect_redis():
    import redis
    # pyrefly: ignore [missing-import]
    from redisvl.extensions.cache.llm import SemanticCache
    # pyrefly: ignore [missing-import]
    from redisvl.utils.vectorize import CustomTextVectorizer

    client = redis.Redis.from_url(REDIS_URL, socket_connect_timeout=2, socket_timeout=2)
    client.ping()  # fail fast here if Redis isn't reachable
    return SemanticCache(
        name=CACHE_NAME,
        vectorizer=CustomTextVectorizer(embed=embed_query),
        redis_client=client,
        distance_threshold=DISTANCE_THRESHOLD,
    )


def _try_init() -> None:
    """Connect once, on first use. Never raises."""
    global _cache, _init_attempted, _available, _backend
    with _init_lock:
        if _init_attempted:
            return

        if not CACHE_ENABLED:
            logger.info("Semantic cache disabled via SEMANTIC_CACHE_ENABLED=false")
        else:
            try:
                _cache, _backend = _connect_redis(), "redis"
            except Exception as e:
                # Covers: redis/redisvl not installed, connection refused, auth
                # failure, a Redis without the search module, etc. The URL is
                # not logged because it can contain a password.
                if MEMORY_FALLBACK:
                    _cache, _backend = MemoryCache(embed_query, DISTANCE_THRESHOLD), "memory"
                    logger.warning(f"Redis unavailable ({type(e).__name__}) — using the in-memory semantic cache")
                else:
                    _cache = None
                    logger.warning(f"Semantic cache unavailable ({type(e).__name__}) — continuing without it")
            if _cache is not None:
                _cache.set_ttl(TTL_SECONDS)
                _available = True
                logger.info(f"Semantic cache ready ({_backend}, threshold={DISTANCE_THRESHOLD}, ttl={TTL_SECONDS}s)")

        _init_attempted = True


def is_available() -> bool:
    """True if the cache is enabled and a backend is ready."""
    _try_init()
    return _available


def backend() -> str:
    """"redis", "memory", or "off"."""
    return _backend if is_available() else "off"


# ---- Public API -------------------------------------------------------

def check(question: str) -> dict | None:
    """
    Look up a semantically similar previously-answered question.

    Returns:
        None                — cache miss, OR cache disabled/unavailable.
                               Either way, the caller should proceed with
                               the normal RAG + LLM pipeline.
        {                   — cache hit
            "answer": str,
            "sources": list[str],
            "matched_question": str,   # the cached prompt that matched
            "distance": float,         # cosine distance (lower = closer)
        }
    """
    _try_init()
    if not _available:
        return None

    normalized = _normalize(question)

    try:
        results = _cache.check(normalized, num_results=5)
    except Exception as e:
        logger.warning(f"Semantic cache lookup failed ({e!r}) — treating as a miss")
        return None

    details = _key_details(normalized)
    top = next((r for r in results if _key_details(r["prompt"]) == details), None)
    if top is None:
        logger.info(f"CACHE MISS: {question!r}")
        return None

    matched_question = top.get("prompt")
    distance = top.get("vector_distance")
    logger.info(
        f"CACHE HIT: {question!r} matched cached question "
        f"{matched_question!r} (distance={distance})"
    )

    return {
        "answer": top.get("response"),
        "sources": _decode_sources(top.get("metadata")),
        "used_search": bool((top.get("metadata") or {}).get("used_search")),
        "matched_question": matched_question,
        "distance": distance,
    }


def store(question: str, answer: str, sources: list[str] | None = None, used_search: bool = False) -> None:
    """
    Cache a freshly generated answer so future semantically similar
    questions can be served instantly. Silently does nothing if the cache
    is disabled/unavailable — callers don't need to check first.
    """
    _try_init()
    if not _available:
        return

    if not answer:
        return  # nothing useful to cache

    try:
        _cache.store(
            prompt=_normalize(question),
            response=answer,
            metadata={"sources": sources or [], "used_search": used_search},
            ttl=WEB_TTL_SECONDS if used_search else TTL_SECONDS,
        )
        logger.info(f"CACHE STORE: {question!r}")
    except Exception as e:
        logger.warning(f"Failed to store response in semantic cache ({e!r})")


def clear() -> None:
    """Flush all cached entries. Useful for tests or a manual cache reset."""
    _try_init()
    if not _available:
        return
    try:
        _cache.clear()
        logger.info("Semantic cache cleared")
    except Exception as e:
        logger.warning(f"Failed to clear semantic cache ({e!r})")


def _decode_sources(metadata) -> list[str]:
    if isinstance(metadata, dict):
        sources = metadata.get("sources", [])
        if isinstance(sources, list):
            return sources
    return []
