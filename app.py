import os
import time
import hashlib
import threading
from collections import OrderedDict

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

# ---------------------------
# CONFIGURATION
# ---------------------------
# Every setting can be changed with an environment variable, without editing code.
# Example:  EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 SIMILARITY_THRESHOLD=0.88 uvicorn app:app
MODEL_COST_PER_1M = float(os.getenv("MODEL_COST_PER_1M", "0.60"))
AVG_TOKENS = int(os.getenv("AVG_TOKENS", "800"))          # estimated tokens per LLM answer
TTL_SECONDS = int(os.getenv("TTL_SECONDS", "86400"))      # 24 hours
MAX_CACHE_SIZE = int(os.getenv("MAX_CACHE_SIZE", "2000"))

# English-only by design: small (~22M params), fast on CPU, free, 384 dimensions.
# Switching model (e.g. to a multilingual one) = change this, re-tune the threshold,
# and start with an empty cache (vectors from different models can't be compared).
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.85"))

# ---------------------------
# APP INITIALIZATION
# ---------------------------
app = FastAPI(title="LLM Semantic Cache")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the embedding model once at startup (not on every request)
model = SentenceTransformer(EMBEDDING_MODEL)

# In-memory LRU cache: key -> {response, embedding, timestamp, application}
cache = OrderedDict()

# Lock so two requests can't change the cache at the same time
cache_lock = threading.Lock()

analytics = {
    "totalRequests": 0,
    "exactHits": 0,
    "semanticHits": 0,
    "cacheMisses": 0,
    "totalTokensSaved": 0,
}

# ---------------------------
# UTILITY FUNCTIONS
# ---------------------------

def normalize(text: str) -> str:
    """Lowercase and collapse extra spaces so 'Reset  Password ' == 'reset password'."""
    return " ".join(text.lower().split())


def make_key(application: str, query: str) -> str:
    """Include the application name so different apps never share answers."""
    return hashlib.md5(f"{application}::{query}".encode()).hexdigest()


def get_embedding(text: str) -> np.ndarray:
    """Real semantic embedding. normalize_embeddings=True gives unit-length vectors."""
    return model.encode(text, normalize_embeddings=True)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """For unit-length vectors, cosine similarity is just the dot product."""
    return float(np.dot(a, b))


def is_expired(entry) -> bool:
    return time.time() - entry["timestamp"] > TTL_SECONDS


def enforce_lru():
    while len(cache) > MAX_CACHE_SIZE:
        cache.popitem(last=False)   # remove least recently used


def call_llm(query: str) -> str:
    """Placeholder for a real LLM API call (OpenAI, Groq, Gemini...)."""
    time.sleep(1.2)   # simulate API latency
    return f"Customer support answer for: {query}"

# ---------------------------
# REQUEST MODEL
# ---------------------------

class QueryRequest(BaseModel):
    query: str
    application: str

# ---------------------------
# MAIN QUERY ENDPOINT
# ---------------------------

@app.post("/")
def handle_query(request: QueryRequest):
    start_time = time.time()
    query = normalize(request.query)
    app_name = request.application
    key = make_key(app_name, query)

    with cache_lock:
        analytics["totalRequests"] += 1

        # 1) Exact match (O(1))
        entry = cache.get(key)
        if entry and is_expired(entry):
            del cache[key]          # lazy TTL: only check the entry we touch
            entry = None
        if entry:
            cache.move_to_end(key)
            analytics["exactHits"] += 1
            analytics["totalTokensSaved"] += AVG_TOKENS
            return build_response(entry["response"], True, "exact", 1.0, key, start_time)

    # Embedding is slow-ish, so compute it outside the lock
    query_embedding = get_embedding(query)

    with cache_lock:
        # 2) Semantic match: find the BEST match, not just the first one
        best_key, best_score = None, -1.0
        expired = []
        for stored_key, value in cache.items():
            if value["application"] != app_name:
                continue
            if is_expired(value):
                expired.append(stored_key)
                continue
            score = cosine_similarity(query_embedding, value["embedding"])
            if score > best_score:
                best_key, best_score = stored_key, score
        for k in expired:
            del cache[k]

        if best_key is not None and best_score >= SIMILARITY_THRESHOLD:
            cache.move_to_end(best_key)
            analytics["semanticHits"] += 1
            analytics["totalTokensSaved"] += AVG_TOKENS
            return build_response(cache[best_key]["response"], True, "semantic",
                                  best_score, best_key, start_time)

    # 3) Cache miss -> call the LLM (outside the lock so others aren't blocked)
    response = call_llm(query)

    with cache_lock:
        analytics["cacheMisses"] += 1
        cache[key] = {
            "response": response,
            "embedding": query_embedding,
            "timestamp": time.time(),
            "application": app_name,
        }
        enforce_lru()

    return build_response(response, False, "miss", best_score, key, start_time)


def build_response(answer, cached, match_type, similarity, key, start_time):
    return {
        "answer": answer,
        "cached": cached,
        "matchType": match_type,                 # "exact", "semantic" or "miss"
        "similarity": round(float(similarity), 3),
        "latency": int((time.time() - start_time) * 1000),
        "cacheKey": key,
    }

# ---------------------------
# ANALYTICS ENDPOINT
# ---------------------------

@app.get("/analytics")
def get_analytics():
    with cache_lock:
        total = analytics["totalRequests"]
        hits = analytics["exactHits"] + analytics["semanticHits"]
        hit_rate = hits / total if total else 0
        tokens_saved = analytics["totalTokensSaved"]
        return {
            "hitRate": round(hit_rate, 2),
            "totalRequests": total,
            "exactHits": analytics["exactHits"],
            "semanticHits": analytics["semanticHits"],
            "cacheMisses": analytics["cacheMisses"],
            "cacheSize": len(cache),
            "estimatedTokensSaved": tokens_saved,
            "estimatedCostSavings": round(tokens_saved / 1_000_000 * MODEL_COST_PER_1M, 4),
            "embeddingModel": EMBEDDING_MODEL,
            "similarityThreshold": SIMILARITY_THRESHOLD,
            "strategies": [
                "exact match caching (MD5)",
                "semantic similarity caching (SentenceTransformer embeddings)",
                "LRU eviction policy",
                "TTL-based expiration",
            ],
        }
