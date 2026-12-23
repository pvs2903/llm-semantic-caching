"""
Find the best similarity threshold for the semantic cache.

Usage:
    python tune_threshold.py                                   # default model
    python tune_threshold.py --model BAAI/bge-small-en-v1.5    # try another model

Reads labelled question pairs from data/threshold_pairs.csv:
    label 1 = same meaning (should be a cache hit)
    label 0 = different meaning (must NOT be a cache hit)
"""
import argparse
import csv
import time

import numpy as np
from sentence_transformers import SentenceTransformer

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="all-MiniLM-L6-v2")
parser.add_argument("--pairs", default="data/threshold_pairs.csv")
parser.add_argument("--max-false-hits", type=int, default=0,
                    help="how many wrong cache hits you can accept")
args = parser.parse_args()

# ---------- 1. Load the labelled pairs ----------
with open(args.pairs, newline="", encoding="utf-8") as f:
    pairs = list(csv.DictReader(f))
for p in pairs:
    p["label"] = int(p["label"])

positives = sum(p["label"] == 1 for p in pairs)
negatives = len(pairs) - positives
print(f"Model: {args.model}")
print(f"Pairs: {len(pairs)}  ({positives} same meaning, {negatives} different meaning)\n")

# ---------- 2. Embed every sentence and score every pair ----------
model = SentenceTransformer(args.model)
texts = sorted({p["query_a"] for p in pairs} | {p["query_b"] for p in pairs})

start = time.time()
vectors = model.encode(texts, normalize_embeddings=True)
ms_per_query = (time.time() - start) * 1000 / len(texts)
vec = dict(zip(texts, vectors))

for p in pairs:
    p["score"] = float(np.dot(vec[p["query_a"]], vec[p["query_b"]]))  # cosine

# ---------- 3. Try every threshold ----------
thresholds = [round(t, 3) for t in np.arange(0.50, 0.99, 0.025)]
rows = []
print(f"{'threshold':>9} | {'paraphrases caught':>18} | {'false hits':>10} | {'precision':>9}")
print("-" * 56)
for t in thresholds:
    tp = sum(p["label"] == 1 and p["score"] >= t for p in pairs)   # correct hits
    fp = sum(p["label"] == 0 and p["score"] >= t for p in pairs)   # wrong hits
    recall = tp / positives
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    rows.append((t, tp, fp, recall, precision))
    print(f"{t:>9.3f} | {tp:>3}/{positives} ({recall:>5.0%})      | {fp:>10} | {precision:>8.0%}")

# ---------- 4. Recommend: lowest threshold with acceptable false hits ----------
ok = [r for r in rows if r[2] <= args.max_false_hits]
print()
if ok:
    best = ok[0]
    print(f"Recommended threshold: {best[0]:.3f}")
    print(f"  catches {best[1]}/{positives} paraphrases ({best[3]:.0%}) "
          f"with {best[2]} false hits")
    if best[3] < 0.5:
        print("  Warning: it misses most paraphrases. This model may not suit your data.")
else:
    print("No threshold meets the false-hit limit. Try a different model.")
print(f"Average embedding time: {ms_per_query:.1f} ms per query\n")

# ---------- 5. Show the hardest cases (what to learn from) ----------
neg = sorted([p for p in pairs if p["label"] == 0], key=lambda p: -p["score"])
pos = sorted([p for p in pairs if p["label"] == 1], key=lambda p: p["score"])

print("Most dangerous different-meaning pairs (highest scores):")
for p in neg[:5]:
    print(f"  {p['score']:.3f}  [{p['category']}]  {p['query_a']}  |  {p['query_b']}")

print("\nHardest same-meaning pairs (lowest scores, most likely to be missed):")
for p in pos[:5]:
    print(f"  {p['score']:.3f}  {p['query_a']}  |  {p['query_b']}")

# Average score per category
print("\nAverage score by category:")
for cat in sorted({p["category"] for p in pairs}):
    s = [p["score"] for p in pairs if p["category"] == cat]
    print(f"  {cat:<16} {np.mean(s):.3f}  (min {min(s):.3f}, max {max(s):.3f})")

# ---------- 6. Save every score for later analysis ----------
out = f"data/scores_{args.model.replace('/', '_')}.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["query_a", "query_b", "label", "category", "score"])
    for p in sorted(pairs, key=lambda p: -p["score"]):
        w.writerow([p["query_a"], p["query_b"], p["label"], p["category"], f"{p['score']:.4f}"])
print(f"\nAll scores saved to {out}")
