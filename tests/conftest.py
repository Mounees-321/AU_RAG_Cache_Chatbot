"""
conftest.py — Shared pytest fixtures

Stubs out heavy external dependencies (embedding model, chromadb, groq,
ddgs) so the test suite runs fast, offline, and without needing
real API keys or downloaded models. This is standard practice: unit tests
should test YOUR logic, not re-verify that third-party libraries work.

pytest automatically discovers this file and applies these fixtures to
every test in the tests/ directory.
"""

import hashlib
import os
import re
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture(autouse=True)
def stub_external_dependencies(monkeypatch, tmp_path):
    """
    Runs automatically before every test. Replaces heavy/network-dependent
    imports with lightweight fakes so tests are fast and deterministic.
    """
    fake_modules = {
        "chromadb": types.ModuleType("chromadb"),
        "groq": types.ModuleType("groq"),
        "ddgs": types.ModuleType("ddgs"),
        "dotenv": types.ModuleType("dotenv"),
    }

    fake_modules["chromadb"].PersistentClient = lambda *a, **k: None
    fake_modules["chromadb"].Settings = lambda *a, **k: None
    fake_modules["groq"].Groq = type(
        "FakeGroq", (), {"__init__": lambda self, *a, **k: None}
    )
    fake_modules["dotenv"].load_dotenv = lambda *a, **k: None

    class FakeDDGS:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def text(self, query, max_results=5):
            return []

    fake_modules["ddgs"].DDGS = FakeDDGS

    for name, module in fake_modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    # Fake embeddings: one dimension per word, so distance = word overlap
    import embeddings

    def fake_embed_query(text):
        vector = [0.0] * 512
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % 512] = 1.0
        return vector

    monkeypatch.setattr(embeddings, "embed", lambda texts: [fake_embed_query(t) for t in texts])
    monkeypatch.setattr(embeddings, "embed_query", fake_embed_query)

    # Every test starts with an empty in-memory cache and no rate-limit history
    import generator
    import rate_limit
    import semantic_cache

    generator._rate_limited_until.clear()
    generator._unreliable_until.clear()

    monkeypatch.setattr(semantic_cache, "_cache", semantic_cache.MemoryCache(fake_embed_query, 0.15))
    monkeypatch.setattr(semantic_cache, "_backend", "memory")
    monkeypatch.setattr(semantic_cache, "_init_attempted", True)
    monkeypatch.setattr(semantic_cache, "_available", True)
    rate_limit._hits.clear()

    import feedback

    monkeypatch.setattr(feedback, "DB_FILE", str(tmp_path / "feedback.db"))

    yield
