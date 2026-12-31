"""
vectorstore.py — Phase 2: Vector Store Layer

Embeds chunks (from chunker.py output) and stores them in a persistent
ChromaDB collection. Also exposes a query() function used by later phases
(re-ranking, routing).

Usage (build the store from scratch):
    python vectorstore.py --build

Usage (quick manual test query):
    python vectorstore.py --query "What courses does the IT department offer?"

Input:
    data/chunks/chunks.json   (produced by chunker.py)
Output:
    data/chroma_db/           (persistent ChromaDB directory)
"""

import argparse
import itertools
import json
import logging
import math
import os
import re
import threading
from collections import Counter

import chromadb

import embeddings
from exceptions import VectorStoreError
from logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

# ---- Config -------------------------------------------------------------

CHUNKS_FILE = os.path.join("data", "chunks", "chunks.json")
CHROMA_DIR = os.path.join("data", "chroma_db")
COLLECTION_NAME = "au_it_department_v2"  # v2: ONNX embeddings, content-hashed ids

DEFAULT_TOP_K = 20  # how many candidates to pull before re-ranking (Phase 3)
BATCH_SIZE = 4  # chunks saved, and so searchable, at a time
RRF_K = 60  # standard reciprocal-rank-fusion constant
CONTEXT_CHARS = 8000  # about 2,200 tokens, what the model gets to read for one question
ROOM_FOR_OTHERS = 1350  # of these, kept for the other pages found: there are two lists of papers
SMALL_PAGE_CHARS = 2500  # such a page is read whole wherever it was found. The list of teachers has 1,500

STOPWORDS = set(
    "a an and are at by can do does for from have how i in is it many me much my of on or "
    "that the there this to was what when where which who will with you your".split()
)
# "List all labs", "give me the names of the labs": this isn't what to look for
COMMANDS = {"list", "all", "show", "give", "tell", "name", "detail"}
# "What did the department publish?" must find the lists of papers, "who teaches?" the teaching staff
SAME_WORD = {
    **dict.fromkeys(["publish", "published", "publication", "article"], "paper"),
    **dict.fromkeys(["teach", "teache", "teacher"], "teaching"),
    "infrastructure": "facilitie",  # as _tokenize() leaves "facilities"
    "offer": "offered",
}


# ---- Core functions -------------------------------------------------------

_collection = None
_keyword_index = None  # (chunks, term counts of each, on how many pages a term is, average length, pages)
_lock = threading.RLock()


def get_collection():
    """Open the collection once and reuse it."""
    global _collection
    with _lock:
        if _collection is None:
            os.makedirs(CHROMA_DIR, exist_ok=True)
            client = chromadb.PersistentClient(
                path=CHROMA_DIR, settings=chromadb.Settings(anonymized_telemetry=False)
            )
            # Vectors are always passed in explicitly (see embeddings.py)
            _collection = client.get_or_create_collection(
                name=COLLECTION_NAME,
                embedding_function=None,
                metadata={"hnsw:space": "cosine"},
            )
        return _collection


def count() -> int:
    return get_collection().count()


def load_chunks(chunks_file: str) -> list[dict]:
    if not os.path.exists(chunks_file):
        raise FileNotFoundError(
            f"{chunks_file} not found — run chunker.py first"
        )
    with open(chunks_file, "r", encoding="utf-8") as f:
        return json.load(f)


def _searchable(chunk: dict) -> str:
    """A chunk from the middle of a page needs the page title to be findable."""
    return embeddings.expand_abbreviations(f"{chunk['source_title'] or ''}\n{chunk['text']}")


def sync_chunks(chunks: list[dict]) -> dict:
    """
    Make the store match `chunks` exactly: embed only new/edited chunks and
    delete ones that no longer exist. New chunks go in before old ones come
    out, so questions asked mid-refresh still find an answer.
    """
    global _keyword_index
    if not chunks:
        # Every page failing at once means the site is down, not empty
        logger.warning("No chunks to sync — keeping the existing knowledge base")
        return {"added": 0, "removed": 0, "total": count()}

    collection = get_collection()
    wanted = {c["chunk_id"]: c for c in chunks}
    existing = set(collection.get(include=[])["ids"])
    new = [c for chunk_id, c in wanted.items() if chunk_id not in existing]
    stale = list(existing - wanted.keys())

    for i in range(0, len(new), BATCH_SIZE):
        batch = new[i:i + BATCH_SIZE]
        collection.upsert(
            ids=[c["chunk_id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=embeddings.embed([_searchable(c) for c in batch]),
            metadatas=[
                {
                    "source_url": c["source_url"],
                    "source_title": c["source_title"] or "Untitled",
                    "chunk_index": c["chunk_index"],
                }
                for c in batch
            ],
        )
    for i in range(0, len(stale), BATCH_SIZE):
        collection.delete(ids=stale[i:i + BATCH_SIZE])

    with _lock:
        _keyword_index = None
    result = {"added": len(new), "removed": len(stale), "total": collection.count()}
    logger.info(f"Vector store synced: {result}")
    return result


def build_vectorstore():
    """Embed chunks.json into ChromaDB. Safe to re-run."""
    sync_chunks(load_chunks(CHUNKS_FILE))


def _tokenize(text: str) -> list[str]:
    words = [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]
    # "professors" must find "Professor"
    words = [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words]
    return [SAME_WORD.get(w, w) for w in words]


def _join(chunks: list[str]) -> str:
    """Put a page back together: a chunk can start with the last words of the one before it."""
    text = re.sub(r"(?<!\w)([^\0]{1,100})\0\1(?!\w)", r"\1", "\0".join(chunks))
    return text.replace("\0.", ".").replace("\0", "\n")


def _get_keyword_index():
    global _keyword_index
    with _lock:
        if _keyword_index is None:
            data = get_collection().get(include=["documents", "metadatas"])
            chunks = [
                {
                    "chunk_id": chunk_id,
                    "text": text,
                    "source_url": meta.get("source_url"),
                    "source_title": meta.get("source_title"),
                }
                for chunk_id, text, meta in zip(data["ids"], data["documents"], data["metadatas"])
            ]
            pages = {}
            for chunk_id, text, meta in sorted(
                zip(data["ids"], data["documents"], data["metadatas"]), key=lambda row: row[2].get("chunk_index", 0)
            ):
                pages.setdefault(meta.get("source_url"), []).append((chunk_id, text))
            terms = [Counter(_tokenize(_searchable(c))) for c in chunks]
            # Pages, not chunks: a title is in every chunk of its page, so "papers" would
            # look like a common word that says little about which page to read
            page_terms = {}
            for chunk, counts in zip(chunks, terms):
                page_terms.setdefault(chunk["source_url"], set()).update(counts)
            frequency = Counter(term for found in page_terms.values() for term in found)
            average = sum(sum(t.values()) for t in terms) / max(len(terms), 1)
            _keyword_index = (chunks, terms, frequency, average or 1.0, pages)
        return _keyword_index


def keyword_search(question: str, top_k: int) -> list[dict]:
    """BM25 search: finds exact course codes and names that embeddings blur."""
    chunks, terms, frequency, average, pages = _get_keyword_index()
    query_terms = set(_tokenize(question)) - COMMANDS
    scored = []
    for chunk, counts in zip(chunks, terms):
        length = sum(counts.values())
        score = 0.0
        for term in query_terms:
            tf = counts.get(term, 0)
            if tf:
                idf = math.log(1 + (len(pages) - frequency[term] + 0.5) / (frequency[term] + 0.5))
                score += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * length / average))
        if score > 0:
            scored.append((score, chunk))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [dict(chunk) for _, chunk in scored[:top_k]]


def _vector_search(question: str, top_k: int) -> list[dict]:
    results = get_collection().query(
        query_embeddings=[embeddings.embed_query(question)],
        n_results=min(top_k, count()),
    )
    return [
        {
            "chunk_id": chunk_id,
            "text": text,
            "source_url": meta.get("source_url"),
            "source_title": meta.get("source_title"),
            "distance": distance,  # lower = more similar (cosine distance)
        }
        for chunk_id, text, meta, distance in zip(
            results["ids"][0], results["documents"][0], results["metadatas"][0], results["distances"][0]
        )
    ]


def query(question: str, top_k: int = DEFAULT_TOP_K) -> list[dict]:
    """
    Hybrid search: vector + keyword results merged with reciprocal rank
    fusion. Returns candidates best-first, ready for the re-ranker (Phase 3).
    """
    try:
        if count() == 0:
            logger.warning("Vector store is empty — run knowledge.py to build it")
            return []

        question = embeddings.expand_abbreviations(question)
        merged, scores = {}, Counter()
        for results in (_vector_search(question, top_k), keyword_search(question, top_k)):
            for rank, chunk in enumerate(results):
                merged.setdefault(chunk["chunk_id"], chunk)
                scores[chunk["chunk_id"]] += 1 / (RRF_K + rank)
        return [merged[chunk_id] for chunk_id, _ in scores.most_common(top_k)]

    except Exception as e:
        raise VectorStoreError("query", str(e)) from e


def _page_text(parts: list[tuple[str, str]], chosen: set[str]) -> str:
    """The chosen chunks of a page in reading order, with … where something is left out."""
    return "\n".join(
        _join([text for _, text in run]) if is_chosen else "…"
        for is_chosen, run in itertools.groupby(parts, key=lambda part: part[0] in chosen)
    )


def read_pages(hits: list[dict]) -> list[dict]:
    """
    Small chunks are good for finding the right page, but not for answering from it:
    "It also includes a Cisco switch" doesn't say which lab that is, and the labs are
    spread over many chunks. So the model reads more of the pages than the hits, as long
    as there is room, in this order:

    1. The page with half of the hits or more: a list of labs, projects or research areas
    2. The other pages: all of small ones, else the top, with the heading and the newest papers
    3. The hits on them
    4. The rest of the first page, or of the best hit's page if no page has half of the hits

    Returns one entry per page.
    """
    if not hits:
        return []
    stored = _get_keyword_index()[4]
    best_hits, pages = {}, {}
    for hit in hits:
        url, part = hit["source_url"], (hit["chunk_id"], hit["text"])
        best_hits.setdefault(url, hit)
        pages.setdefault(url, list(stored.get(url, [])))
        if part not in pages[url]:  # the site is being read again right now
            pages[url].append(part)

    chosen, room = set(), CONTEXT_CHARS

    def read(parts: list[tuple[str, str]], keep: int = 0):
        """Add these chunks in order until one doesn't fit, with `keep` characters to spare."""
        nonlocal room
        for chunk_id, text in parts:
            if chunk_id not in chosen:
                if len(text) > room - keep:
                    break
                chosen.add(chunk_id)
                room -= len(text)

    main, count = Counter(hit["source_url"] for hit in hits).most_common(1)[0]
    if count * 2 >= len(hits):
        read([(hit["chunk_id"], hit["text"]) for hit in hits if hit["source_url"] == main])
        read(pages[main], keep=ROOM_FOR_OTHERS if count < len(hits) else 0)
    else:
        main = hits[0]["source_url"]
    for url, parts in pages.items():
        if url != main:
            small = sum(len(text) for _, text in parts) <= SMALL_PAGE_CHARS
            read(parts if small else parts[:2])
    for hit in hits:
        read([(hit["chunk_id"], hit["text"])])
    read(pages[main])

    return [
        {**best_hits[url], "text": _page_text(parts, chosen)}
        for url, parts in pages.items() if any(chunk_id in chosen for chunk_id, _ in parts)
    ]


# ---- CLI -------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Build or query the RAG vector store")
    parser.add_argument("--build", action="store_true", help="Embed chunks and build the vector store")
    parser.add_argument("--query", type=str, help="Run a test query against the vector store")
    parser.add_argument("--top_k", type=int, default=5, help="Number of results to show for --query")
    args = parser.parse_args()

    if args.build:
        build_vectorstore()
    elif args.query:
        results = query(args.query, top_k=args.top_k)
        print(f"\nTop {len(results)} results for: {args.query!r}\n")
        for i, r in enumerate(results, 1):
            print(f"--- Result {i} ---")
            print(f"Source: {r['source_title']} ({r['source_url']})")
            print(f"Text: {r['text'][:200]}...")
            print()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
