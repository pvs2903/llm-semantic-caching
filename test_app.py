"""
Unit tests for the semantic cache.

The real embedding model and the LLM call are replaced with fast fakes,
so these tests run in well under a second and need no model download.

    pytest -v test_app.py
"""
import hashlib
import sys
import time
import types

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Fake SentenceTransformer (installed BEFORE importing app)
# ---------------------------------------------------------------------------
DIM = 64


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def _random_unit(text):
    """Deterministic pseudo-random vector per text: unrelated texts score ~0."""
    seed = int(hashlib.md5(text.encode()).hexdigest()[:8], 16)
    return _unit(np.random.default_rng(seed).standard_normal(DIM))


_e1 = np.zeros(DIM); _e1[0] = 1.0
_e2 = np.zeros(DIM); _e2[1] = 1.0

# Hand-made vectors so we control which queries count as paraphrases.
KNOWN = {
    "how do i reset my password?": _unit(_e1),
    "how can i reset my password?": _unit(_e1 + 0.2 * _e2),   # cos ~0.98 -> semantic hit
}


class FakeModel:
    def __init__(self, *args, **kwargs):
        pass

    def encode(self, text, normalize_embeddings=True):
        return KNOWN.get(text, _random_unit(text))


fake_st = types.ModuleType("sentence_transformers")
fake_st.SentenceTransformer = FakeModel
sys.modules["sentence_transformers"] = fake_st

import app as cache_app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(cache_app.app)


@pytest.fixture(autouse=True)
def reset_state(monkeypatch):
    """Empty cache, zeroed analytics and an instant fake LLM for every test."""
    cache_app.cache.clear()
    for k in cache_app.analytics:
        cache_app.analytics[k] = 0
    monkeypatch.setattr(cache_app, "call_llm", lambda q: f"answer: {q}")
    yield


def ask(query, application="support"):
    r = client.post("/", json={"query": query, "application": application})
    assert r.status_code == 200
    return r.json()


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def test_normalize_lowercases_and_collapses_spaces():
    assert cache_app.normalize("  Reset   PASSWORD ") == "reset password"


def test_make_key_is_deterministic():
    assert cache_app.make_key("a", "q") == cache_app.make_key("a", "q")


def test_make_key_differs_per_application():
    assert cache_app.make_key("a", "q") != cache_app.make_key("b", "q")


def test_cosine_similarity_identical_vectors():
    v = _unit([1, 2, 3])
    assert cache_app.cosine_similarity(v, v) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal_vectors():
    assert cache_app.cosine_similarity(_e1, _e2) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Query endpoint
# ---------------------------------------------------------------------------

def test_first_request_is_miss():
    r = ask("How do I reset my password?")
    assert r["cached"] is False
    assert r["matchType"] == "miss"


def test_repeat_is_exact_hit():
    ask("How do I reset my password?")
    r = ask("How do I reset my password?")
    assert r["cached"] is True
    assert r["matchType"] == "exact"
    assert r["similarity"] == 1.0


def test_normalized_repeat_is_exact_hit():
    ask("How do I reset my password?")
    r = ask("  HOW do I   reset my PASSWORD?  ")
    assert r["matchType"] == "exact"


def test_paraphrase_is_semantic_hit():
    first = ask("How do I reset my password?")
    r = ask("How can I reset my password?")
    assert r["matchType"] == "semantic"
    assert r["similarity"] >= cache_app.SIMILARITY_THRESHOLD
    assert r["answer"] == first["answer"]


def test_unrelated_query_is_miss():
    ask("How do I reset my password?")
    r = ask("Do you ship internationally?")
    assert r["matchType"] == "miss"


def test_applications_do_not_share_exact_matches():
    ask("How do I reset my password?", application="support")
    r = ask("How do I reset my password?", application="billing")
    assert r["matchType"] == "miss"


def test_applications_do_not_share_semantic_matches():
    ask("How do I reset my password?", application="support")
    r = ask("How can I reset my password?", application="billing")
    assert r["matchType"] == "miss"


def test_expired_entry_is_miss(monkeypatch):
    ask("How do I reset my password?")
    for entry in cache_app.cache.values():
        entry["timestamp"] = time.time() - cache_app.TTL_SECONDS - 1
    r = ask("How do I reset my password?")
    assert r["matchType"] == "miss"
    assert len(cache_app.cache) == 1   # old entry removed, new one stored


def test_lru_evicts_least_recently_used(monkeypatch):
    monkeypatch.setattr(cache_app, "MAX_CACHE_SIZE", 2)
    ask("question one")
    ask("question two")
    ask("question three")
    assert len(cache_app.cache) == 2
    assert ask("question one")["matchType"] == "miss"


def test_lru_keeps_recently_used_entry(monkeypatch):
    monkeypatch.setattr(cache_app, "MAX_CACHE_SIZE", 2)
    ask("question one")
    ask("question two")
    ask("question one")            # touch -> most recently used
    ask("question three")          # evicts "question two"
    assert ask("question one")["matchType"] == "exact"


# ---------------------------------------------------------------------------
# Analytics endpoint
# ---------------------------------------------------------------------------

def test_analytics_counts():
    ask("How do I reset my password?")    # miss
    ask("How do I reset my password?")    # exact
    ask("How can I reset my password?")   # semantic
    ask("Do you ship internationally?")   # miss
    a = client.get("/analytics").json()
    assert a["totalRequests"] == 4
    assert a["exactHits"] == 1
    assert a["semanticHits"] == 1
    assert a["cacheMisses"] == 2
    assert a["hitRate"] == 0.5
    assert a["estimatedTokensSaved"] == 2 * cache_app.AVG_TOKENS
    assert a["cacheSize"] == 2
