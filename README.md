# LLM Semantic Cache

A FastAPI caching layer that sits in front of an LLM API and answers repeated or reworded questions from a cache, so the LLM is called less often. This saves money and cuts response time.

## How it works

```
POST /  {query, application}
  │
  ├─ 1. Normalize      lowercase, collapse spaces
  ├─ 2. Exact match    MD5(application + query) → O(1) dict lookup        → hit: return
  ├─ 3. Semantic match embed query (SentenceTransformer), cosine similarity
  │                    against cached entries of the same application,
  │                    take the best score ≥ threshold                      → hit: return
  └─ 4. Miss           call the LLM, store {answer, embedding, timestamp},
                       evict the least recently used entry if over capacity

GET /analytics → requests, exact hits, semantic hits, misses, hit rate, estimated savings
```

- **TTL:** entries expire after 24 hours (checked lazily when an entry is touched).
- **LRU:** at most 2,000 entries; the least recently used entry is evicted first.
- **Isolation:** each `application` has its own cache space.
- **Thread-safe:** a lock protects the cache; slow work (embedding, LLM call) runs outside it.

## Tech stack

Python · FastAPI · Uvicorn · Pydantic · SentenceTransformers (`all-MiniLM-L6-v2`) · NumPy · `OrderedDict` · `hashlib` (MD5) · pytest

## Run it

```bash
pip install -r requirements.txt
uvicorn app:app --reload        # first run downloads the embedding model (~90 MB)
python benchmark.py             # in a second terminal: 20-query benchmark
pytest -v test_app.py           # 16 unit tests (model and LLM are mocked)
python tune_threshold.py        # pick the similarity threshold from labelled pairs
```

### Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Any SentenceTransformers model |
| `SIMILARITY_THRESHOLD` | `0.85` | Minimum cosine score for a semantic hit |
| `TTL_SECONDS` | `86400` | Entry lifetime |
| `MAX_CACHE_SIZE` | `2000` | Max entries before LRU eviction |

## Example

```bash
curl -X POST localhost:8000/ -H "Content-Type: application/json" \
     -d '{"query": "How do I reset my password?", "application": "support"}'
```

```json
{"answer": "...", "cached": true, "matchType": "semantic", "similarity": 0.89, "latency": 12, "cacheKey": "..."}
```

## Design decisions

- **Exact layer before semantic layer:** repeats are common, and an MD5 lookup skips the embedding model entirely. Cosine similarity is approximate; an exact match is guaranteed correct.
- **Small English model:** the embedding runs on every request, so it must stay far faster than the LLM call it replaces. Paid embedding APIs would add network latency, an external dependency and send user data to a third party.
- **Best match, not first match:** the cache returns the highest-scoring entry above the threshold.
- **Threshold trade-off:** too low returns wrong answers; too high misses paraphrases. Tune it on labelled paraphrase pairs (`data/threshold_pairs.csv` + `tune_threshold.py`).

## Limitations and next steps

- The LLM call is simulated in `call_llm()`; plug in a real API there.
- In-memory cache → move to **Redis** for persistence and multiple servers.
- Linear similarity scan → **ANN index** (HNSW via pgvector / FAISS) for millions of entries.
- Multilingual support → swap in a multilingual model and store the language with each entry.
- Skip caching personal queries ("my order status") and add topic-based invalidation.
