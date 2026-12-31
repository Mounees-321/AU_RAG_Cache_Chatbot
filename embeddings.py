"""
embeddings.py — One shared embedding model for retrieval AND the semantic cache.

Runs all-MiniLM-L6-v2 through ONNX Runtime instead of PyTorch. Same model,
but without the multi-hundred-MB torch dependency, so the app fits on small
(512 MB) cloud instances.
"""

import os
import re
import threading
from functools import lru_cache

# ONNX Runtime reports usage to Microsoft by default. Read when it is imported.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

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
    "ar": "augmented reality",
    "vr": "virtual reality",
}
_ABBREVIATION_RE = re.compile(r"\b(" + "|".join(ABBREVIATIONS) + r")\b", re.IGNORECASE)


def expand_abbreviations(text: str) -> str:
    return _ABBREVIATION_RE.sub(lambda m: ABBREVIATIONS[m.group(1).lower()], text)


def _load_model():
    import onnxruntime
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    providers = ["CPUExecutionProvider"]
    model = ONNXMiniLM_L6_V2(preferred_providers=providers)
    model._download_model_if_not_exists()

    # Chroma pads every text to 256 tokens, so a ten-word question costs as much
    # CPU as a full page. The padding is masked out: vectors are the same without.
    model.tokenizer.no_padding()

    # The default is one spinning thread per core of the host machine, which
    # wastes most of a small instance's CPU share.
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    path = os.path.join(model.DOWNLOAD_PATH, model.EXTRACTED_FOLDER_NAME, "model.onnx")
    model.model = onnxruntime.InferenceSession(path, options, providers=providers)
    return model


def embed(texts: list[str]) -> list[list[float]]:
    """Embed texts one at a time: unpadded texts differ in length, and it keeps memory low."""
    global _model
    with _lock:
        if _model is None:
            _model = _load_model()
    # Outside the lock, so that a student's question needn't wait for a whole re-index
    return [[float(x) for x in _model([text])[0]] for text in texts]


@lru_cache(maxsize=256)
def _embed_one(text: str) -> tuple[float, ...]:
    return tuple(embed([text])[0])


def embed_query(text: str) -> list[float]:
    """Embed one query (memoized: cache lookup and store share the vector)."""
    return list(_embed_one(text))
