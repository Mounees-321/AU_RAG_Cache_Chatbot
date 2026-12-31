"""
reranker.py — Phase 3: Re-ranking Layer

Takes the top-K candidates from vector search (bi-encoder — fast but coarse)
and re-scores them with a cross-encoder (slow but precise) to surface the
most genuinely relevant chunks for the final answer.

Why two stages instead of one:
    - Bi-encoders (used in vectorstore.py) embed the query and each chunk
      SEPARATELY, then compare vectors. Fast, scales to millions of chunks,
      but loses some nuance since query and chunk never "see" each other
      directly.
    - Cross-encoders embed the query and chunk TOGETHER in one pass, so the
      model can directly compare them. Much more accurate, but too slow to
      run over an entire vector store — hence: use it only on the vector
      search's top 20 candidates, not all chunks.

Usage:
    python reranker.py --query "What courses does the IT department offer?"

Input:
    Candidates from vectorstore.query() (Phase 2)
Output:
    Top-N re-ranked chunks, ready for generation (Phase 4)
"""

import argparse
import logging
import os
import threading

from dotenv import load_dotenv

import vectorstore

load_dotenv()
logger = logging.getLogger(__name__)

# ---- Config -------------------------------------------------------------

# Small, fast, well-regarded cross-encoder for re-ranking. Runs on CPU fine.
CROSS_ENCODER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"  # ONNX export, no PyTorch

# Off by default: the order of the hybrid search is used as it is. The LLM reads more than
# the chunks that were found, and in tests it got the facts it needed for fewer questions
# with re-ranking (336 of 363) than without (350). It is also too slow for 0.1 CPU.
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "false").strip().lower() in ("true", "1", "yes", "on")

RETRIEVE_TOP_K = 20   # candidates pulled from vector search before re-ranking
RERANK_TOP_N = 8      # final number of chunks kept after re-ranking

# A cross-encoder score below this suggests the KB probably doesn't have a
# good answer — used later by router.py to decide whether to fall back to
# live web search. Tune this after looking at real scores for your data.
CONFIDENCE_THRESHOLD = 0.0


# ---- Core functions -------------------------------------------------------

_model_cache = None
_load_failed = False
_lock = threading.Lock()


class OnnxCrossEncoder:
    def __init__(self, model_name: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name)

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        return list(self._model.rerank_pairs(pairs))


def get_cross_encoder():
    """
    Load the cross-encoder once and reuse it (loading is the slow part).
    Returns None if disabled or unavailable: the search order is used then.
    """
    global _model_cache, _load_failed
    with _lock:
        if _model_cache is None and RERANK_ENABLED and not _load_failed:
            logger.info(f"Loading cross-encoder model: {CROSS_ENCODER_MODEL}")
            try:
                _model_cache = OnnxCrossEncoder(CROSS_ENCODER_MODEL)
            except Exception as e:
                _load_failed = True
                logger.warning(f"Re-ranker unavailable ({e!r}) — using hybrid search order")
        return _model_cache


def warm_up() -> None:
    """Load the model ahead of the first question."""
    model = get_cross_encoder()
    if model is not None:
        model.predict([("warm", "up")])


def rerank(query: str, candidates: list[dict], top_n: int = RERANK_TOP_N) -> list[dict]:
    """
    Re-score vector search candidates with a cross-encoder.

    Args:
        query: the user's question
        candidates: list of dicts from vectorstore.query(), each with a "text" field
        top_n: how many top results to return after re-ranking

    Returns:
        candidates list, re-ordered and trimmed to top_n, each with an added
        "rerank_score" field (higher = more relevant)
    """
    if not candidates:
        return []

    model = get_cross_encoder()
    if model is None:
        return candidates[:top_n]

    # Cross-encoder expects (query, document) pairs
    pairs = [(query, f"{c['source_title']}\n{c['text']}" if c.get("source_title") else c["text"]) for c in candidates]
    scores = model.predict(pairs)

    for candidate, score in zip(candidates, scores):
        candidate["rerank_score"] = float(score)

    ranked = sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)
    return ranked[:top_n]


def retrieve_and_rerank(query: str, retrieve_k: int = RETRIEVE_TOP_K, rerank_n: int = RERANK_TOP_N) -> list[dict]:
    """
    Full pipeline: vector search -> cross-encoder re-rank -> read the pages found.
    This is the function later phases (generator.py, router.py) will call.
    """
    logger.info(f"Retrieving top {retrieve_k} candidates for: {query!r}")
    candidates = vectorstore.query(query, top_k=retrieve_k)

    if not candidates:
        logger.warning("No candidates returned from vector store")
        return []

    logger.info(f"Re-ranking {len(candidates)} candidates -> top {rerank_n}")
    return vectorstore.read_pages(rerank(query, candidates, top_n=rerank_n))


def is_confident(reranked_results: list[dict], threshold: float = CONFIDENCE_THRESHOLD) -> bool:
    """
    Quick heuristic: does the top result score high enough to trust the KB
    answer, or should router.py (Phase 5) fall back to live search?
    """
    if not reranked_results:
        return False
    return reranked_results[0].get("rerank_score", float("-inf")) >= threshold


# ---- CLI -------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Test retrieval + re-ranking")
    parser.add_argument("--query", type=str, required=True, help="Question to test")
    parser.add_argument("--retrieve_k", type=int, default=RETRIEVE_TOP_K)
    parser.add_argument("--rerank_n", type=int, default=RERANK_TOP_N)
    args = parser.parse_args()

    results = retrieve_and_rerank(args.query, args.retrieve_k, args.rerank_n)

    print(f"\nTop {len(results)} re-ranked results for: {args.query!r}\n")
    for i, r in enumerate(results, 1):
        print(f"--- Rank {i} | rerank_score={r.get('rerank_score', 'n/a')} ---")
        print(f"Source: {r['source_title']} ({r['source_url']})")
        print(f"Text: {r['text'][:200]}...")
        print()

    print(f"Confident enough to trust KB answer: {is_confident(results)}")


if __name__ == "__main__":
    main()
