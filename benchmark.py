"""
Benchmark the running cache with 20 queries: new questions, exact repeats,
paraphrases and unrelated questions.

    uvicorn app:app            # terminal 1
    python benchmark.py        # terminal 2
    python benchmark.py --url http://localhost:8000 --app support
"""
import argparse

import requests

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://localhost:8000")
parser.add_argument("--app", default="benchmark")
args = parser.parse_args()

# (kind, query, expected result)
QUERIES = [
    # 5 new questions -> miss
    ("new",        "How do I reset my password?",                  "miss"),
    ("new",        "What are your customer care hours?",           "miss"),
    ("new",        "How can I track my order?",                    "miss"),
    ("new",        "Do you ship internationally?",                 "miss"),
    ("new",        "What is your refund policy?",                  "miss"),
    # 5 exact repeats (with case/space noise) -> exact
    ("repeat",     "How do I reset my password?",                  "exact"),
    ("repeat",     "what are your customer care hours?",           "exact"),
    ("repeat",     "How can I   track my order?",                  "exact"),
    ("repeat",     "DO YOU SHIP INTERNATIONALLY?",                 "exact"),
    ("repeat",     "What is your refund policy?",                  "exact"),
    # 6 paraphrases -> semantic (depends on model + threshold)
    ("paraphrase", "I forgot my password, how can I change it?",   "semantic"),
    ("paraphrase", "When is customer support available?",          "semantic"),
    ("paraphrase", "Where can I see my order status?",             "semantic"),
    ("paraphrase", "Do you offer overseas shipping?",              "semantic"),
    ("paraphrase", "Can I get a refund if I'm not satisfied?",     "semantic"),
    ("paraphrase", "Steps to reset password",                      "semantic"),
    # 4 unrelated -> miss
    ("unrelated",  "Is there a mobile app?",                       "miss"),
    ("unrelated",  "How do I apply a coupon code?",                "miss"),
    ("unrelated",  "How do I delete my account?",                  "miss"),
    ("unrelated",  "What payment methods do you accept?",          "miss"),
]


def main():
    print(f"{'#':>2}  {'kind':<10} {'expected':<8} {'got':<8} {'sim':>6} {'ms':>6}  query")
    print("-" * 90)
    correct = 0
    latencies = {"hit": [], "miss": []}
    for i, (kind, query, expected) in enumerate(QUERIES, 1):
        r = requests.post(f"{args.url}/", json={"query": query, "application": args.app}, timeout=30)
        r.raise_for_status()
        d = r.json()
        got = d["matchType"]
        ok = got == expected
        correct += ok
        latencies["hit" if d["cached"] else "miss"].append(d["latency"])
        mark = "" if ok else "  <-- unexpected"
        print(f"{i:>2}  {kind:<10} {expected:<8} {got:<8} {d['similarity']:>6.3f} {d['latency']:>6}  {query}{mark}")

    print("-" * 90)
    print(f"Matched expectation: {correct}/{len(QUERIES)}")
    for k, v in latencies.items():
        if v:
            print(f"Average {k} latency: {sum(v) / len(v):.0f} ms  ({len(v)} requests)")

    a = requests.get(f"{args.url}/analytics", timeout=10).json()
    print("\nServer analytics:")
    for k in ("totalRequests", "exactHits", "semanticHits", "cacheMisses", "hitRate",
              "estimatedTokensSaved", "estimatedCostSavings", "embeddingModel", "similarityThreshold"):
        print(f"  {k:<22} {a[k]}")
    print("\nNote: analytics include every request since the server started.")


if __name__ == "__main__":
    main()
