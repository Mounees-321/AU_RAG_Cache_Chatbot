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
    SEMANTIC_CACHE_THRESHOLD     default: 0.25   (cosine distance cutoff —
                                                   LOWER = stricter match;
                                                   0 = exact only. Both
                                                   questions must also use the
                                                   same important words)
    SEMANTIC_CACHE_TTL_SECONDS   default: 86400  (24h — how long a cached
                                                   answer stays valid; never
                                                   past midnight in India)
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
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

from embeddings import embed_query, expand_abbreviations

load_dotenv()
logger = logging.getLogger(__name__)

# ---- Config (all overridable via .env / real env vars) --------------------

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

_enabled_raw = os.getenv("SEMANTIC_CACHE_ENABLED", "true").strip().lower()
CACHE_ENABLED = _enabled_raw not in ("false", "0", "no", "off")

DISTANCE_THRESHOLD = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.25"))
TTL_SECONDS = int(os.getenv("SEMANTIC_CACHE_TTL_SECONDS", str(24 * 60 * 60)))
CACHE_NAME = os.getenv("SEMANTIC_CACHE_NAME", "au_it_rag_cache")

# Web answers go stale much faster than department pages
WEB_TTL_SECONDS = int(os.getenv("SEMANTIC_CACHE_WEB_TTL_SECONDS", str(60 * 60)))

# Without Redis, cache in process memory instead of not caching at all
MEMORY_FALLBACK = os.getenv("SEMANTIC_CACHE_MEMORY_FALLBACK", "true").strip().lower() not in ("false", "0", "no", "off")

# ---- Lazy, fail-open initialization ---------------------------------------
# We don't connect to Redis at import time: importing this module must
# never crash the app just because Redis happens to be down. Connection is
# attempted lazily, on first use. If Redis is down, or breaks later, the cache
# moves to memory and a background thread keeps trying to get Redis back.

RECONNECT_SECONDS = 60

_cache = None          # redisvl SemanticCache or MemoryCache, once initialized
_backend = None        # "redis" or "memory"
_init_lock = threading.Lock()
_init_attempted = False
_available = False     # True once a cache backend is ready
_reconnecting = False
_clear_on_connect = False  # the knowledge base changed while Redis was away


def normalize(question: str) -> str:
    """
    Strip incidental formatting differences (whitespace, casing, trailing
    punctuation) before embedding, so the cache's distance calculation is
    spent on real wording differences, not "?" vs "" or a trailing newline.
    """
    return expand_abbreviations(question.strip().rstrip("?.! \n\t").lower())


# Embeddings barely separate questions that differ in one detail: "is there a lab
# on Monday" and "... on Tuesday" are 0.04 apart, well inside any usable threshold.
# So an answer is reused only if both questions also contain the same words, apart
# from these, which don't change what is being asked.
_FILLER = set(
    "a an the is are am be do does can could will would i me you your this that these those there here "
    "of in on at by for from to with about and or as any some all also what whats which "
    "tell show give list find get know want need like please kindly detail info information "
    "have has offer available it department anna university".split()
)
_NUMBER_WORDS = {
    word: str(value)
    for value, words in enumerate(
        ["first one i", "second two ii", "third three iii", "fourth four iv", "fifth five v",
         "sixth six vi", "seventh seven vii", "eighth eight viii"], 1)
    for word in words.split()
    if word != "i"  # far more often the pronoun
}
_SAME_MEANING = [(re.compile(pattern), replacement) for pattern, replacement in [
    (r"'s\b", ""),
    (r"\b([bm])\.?\s?(tech|sc)\b", r"\1\2"),
    (r"\bph\.?\s?d\b", "phd"),
    (r"\b(e-?mail|mail)( id| address)?\b", "email"),
    (r"\b(contact|phone|mobile|telephone) (number|no)\b|\b(mobile|telephone)\b", "phone"),
    (r"\bcontact email\b", "email"),
    (r"\b(how many|(total )?(number|count) of)\b", "howmany"),
    (r"\b(faculty|staff) members?\b", r"\1"),
    (r"\btime table\b", "timetable"),
    (r"\bexaminations?\b", "exam"),
    (r"\bdates?\b", "when"),
    (r"\bnames?\b", "who"),
]]


def _stem(word: str) -> str:
    """Drop common endings, so that "courses offered" equals "offer a course"."""
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    for ending in ("ing", "ed"):
        if word.endswith(ending) and len(word) >= len(ending) + 3:
            word = word[:-len(ending)]
            break
    if len(word) > 3 and word[-1] == "e":
        word = word[:-1]
    return word[:-1] + "i" if len(word) > 3 and word[-1] == "y" else word


_FILLER_STEMS = {_stem(word) for word in _FILLER}


def _asks_the_same(question: str, other: str) -> bool:
    """True if two normalized questions agree on every word that matters."""
    if question == other:
        return True

    def words_of(text: str) -> tuple[list[str], set[str]]:
        for pattern, replacement in _SAME_MEANING:
            text = pattern.sub(replacement, text)
        words, important = [], set()
        for word in re.findall(r"\b[a-z]\.|[^\W_]+", text):
            word = re.sub(r"^(\d+)(st|nd|rd|th)$", r"\1", word)
            word = _NUMBER_WORDS.get(word) or _stem(word)
            words.append(word)
            if word not in _FILLER_STEMS:
                important.add(word.rstrip("."))  # "a." is an initial, "a" is not
        return words, important

    (words, important), (other_words, other_important) = words_of(question), words_of(other)
    if not important or important != other_important:
        return False
    # "from IT to CSE" and "from CSE to IT" use the same words
    order_matters = "to" in words or "not" in words
    return not order_matters or words == other_words or sorted(words) != sorted(other_words)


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
        self._entries: dict[str, dict] = {}
        self._lock = threading.Lock()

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
            "expires": time.time() + (ttl or float("inf")),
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
    # No default TTL here: redisvl would reset an entry's expiry to it on every
    # hit, so popular answers would never go stale. store() sets each TTL.
    return SemanticCache(
        name=CACHE_NAME,
        vectorizer=CustomTextVectorizer(embed=embed_query),
        redis_client=client,
        distance_threshold=DISTANCE_THRESHOLD,
    )


def _use_redis() -> None:
    """Switch to Redis. Raises if it isn't usable."""
    global _cache, _available, _backend, _clear_on_connect, _reconnecting
    cache = _connect_redis()
    if _clear_on_connect:
        cache.clear()
        _clear_on_connect = False
    _reconnecting = False  # before the switch, so that a new failure starts a new thread
    _cache, _backend, _available = cache, "redis", True


def _use_memory(error: Exception) -> None:
    """Carry on without Redis."""
    global _cache, _available, _backend, _reconnecting
    if MEMORY_FALLBACK:
        _cache, _backend, _available = MemoryCache(embed_query, DISTANCE_THRESHOLD), "memory", True
    else:
        _cache, _backend, _available = None, None, False
    # Covers: redis/redisvl not installed, connection refused, auth failure, a
    # Redis without the search module, etc. The URL is not logged because it
    # can contain a password.
    logger.warning(f"Redis unavailable ({type(error).__name__}) — "
                   + ("using the in-memory semantic cache" if MEMORY_FALLBACK else "continuing without a cache"))
    if os.getenv("REDIS_URL") and not _reconnecting:
        _reconnecting = True
        threading.Thread(target=_reconnect, name="redis-reconnect", daemon=True).start()


def _reconnect() -> None:
    """Runs in the background until Redis is back. The first try is immediate: it may only have been emptied."""
    while True:
        try:
            _use_redis()
            logger.info("Redis is back — semantic cache moved to it")
            return
        except Exception:
            time.sleep(RECONNECT_SECONDS)


def _try_init() -> None:
    """Connect once, on first use. Never raises."""
    global _init_attempted
    with _init_lock:
        if _init_attempted:
            return

        if not CACHE_ENABLED:
            logger.info("Semantic cache disabled via SEMANTIC_CACHE_ENABLED=false")
        else:
            try:
                _use_redis()
            except Exception as e:
                _use_memory(e)
            if _available:
                logger.info(f"Semantic cache ready ({_backend}, threshold={DISTANCE_THRESHOLD}, ttl={TTL_SECONDS}s)")

        _init_attempted = True


def _on_error(operation: str, cache, error: Exception) -> None:
    """A lookup or store failed. If that was Redis, stop using it: each further try could take seconds."""
    logger.warning(f"Semantic cache {operation} failed ({error!r})")
    with _init_lock:
        if _backend == "redis" and _cache is cache:
            _use_memory(error)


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

    normalized, cache = normalize(question), _cache

    try:
        results = cache.check(normalized, num_results=5)
    except Exception as e:
        _on_error("lookup", cache, e)
        return None

    top = next((r for r in results if _asks_the_same(normalized, r["prompt"])), None)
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


def _seconds_left_today() -> int:
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1, int((midnight - now).total_seconds()))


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

    cache = _cache
    try:
        cache.store(
            prompt=normalize(question),
            response=answer,
            metadata={"sources": sources or [], "used_search": used_search},
            # "Is there an exam tomorrow?" has a different answer after midnight
            ttl=min(WEB_TTL_SECONDS if used_search else TTL_SECONDS, _seconds_left_today()),
        )
        logger.info(f"CACHE STORE: {question!r}")
    except Exception as e:
        _on_error("store", cache, e)


def clear() -> None:
    """Flush all cached entries, because the knowledge base changed."""
    global _clear_on_connect
    _try_init()
    if not _available:
        return
    cache = _cache
    _clear_on_connect = _backend != "redis"
    try:
        cache.clear()
        logger.info("Semantic cache cleared")
    except Exception as e:
        _clear_on_connect = True
        _on_error("clear", cache, e)


def _decode_sources(metadata) -> list[str]:
    if isinstance(metadata, dict):
        sources = metadata.get("sources", [])
        if isinstance(sources, list):
            return sources
    return []
