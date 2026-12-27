"""
embeddings.py — One shared embedding model for retrieval AND the semantic cache.

Runs all-MiniLM-L6-v2 through ONNX Runtime instead of PyTorch. Same model,
but without the multi-hundred-MB torch dependency, so the app fits on small
(512 MB) cloud instances.
"""

import re
import threading
from functools import lru_cache

_model = None
_lock = threading.Lock()

# Campus shorthand the embedding model doesn't understand. Without this,
# "who is the hod" and "who is the head of the department" are nearly
# unrelated as far as vector search is concerned.
ABBREVIATIONS = {
    "hod": "head of the department",
    "dept": "department",
    "sem": "semester",
    "ug": "undergraduate",
    "pg": "postgraduate",
    "prof": "professor",
    "asst": "assistant",
    "assoc": "associate",
}
_ABBREVIATION_RE = re.compile(r"\b(" + "|".join(ABBREVIATIONS) + r")\b", re.IGNORECASE)


def expand_abbreviations(text: str) -> str:
    return _ABBREVIATION_RE.sub(lambda m: ABBREVIATIONS[m.group(1).lower()], text)


def embed(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts."""
    global _model
    with _lock:
        if _model is None:
            from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

            _model = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
        return [[float(x) for x in vector] for vector in _model(texts)]


@lru_cache(maxsize=256)
def _embed_one(text: str) -> tuple[float, ...]:
    return tuple(embed([text])[0])


def embed_query(text: str) -> list[float]:
    """Embed one query (memoized: cache lookup and store share the vector)."""
    return list(_embed_one(text))
