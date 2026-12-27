"""Recompute rankings, grouped metrics and paired bootstrap differences offline."""

import argparse
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from dataset import ROOT, inputs, load


def tokens(text):
    parts = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]+", text.lower())
    return [
        tok
        for part in parts
        for tok in (
            [part]
            if part.isascii() or len(part) == 1
            else [part[i : i + 2] for i in range(len(part) - 1)]
        )
    ]


def rank(scores):
    return sorted(scores, key=lambda key: (-scores[key], key))


class BM25:
    def __init__(self, docs):
        self.freq = {key: Counter(tokens(text)) for key, text in docs.items()}
        self.length = {key: sum(row.values()) for key, row in self.freq.items()}
        self.avg = mean(self.length.values()) or 1
        self.df = Counter(t for row in self.freq.values() for t in row)

    def search(self, text, k1=1.2, b=0.75):
        terms = set(tokens(text))
        scores = {}
        for key, row in self.freq.items():
            norm = k1 * (1 - b + b * self.length[key] / self.avg)
            value = 0.0
            for term in sorted(terms & row.keys()):
                df = self.df[term]
                weight = math.log1p((len(self.freq) - df + 0.5) / (df + 0.5))
                value += weight * (k1 + 1) * row[term] / (row[term] + norm)
            if value > 0:
                scores[key] = value
        return rank(scores)


def fuse(*lists, k=60, depth=10):
    """Reciprocal rank fusion. A missing result contributes zero."""
    if k < 0 or depth < 1:
        raise ValueError("invalid fusion parameters")
    scores = Counter()
    for docs in lists:
        for position, key in enumerate(list(dict.fromkeys(docs))[:depth], 1):
            scores[key] += 1 / (k + position)
    return rank(scores)


def metrics(order, gold):
    if not gold or len(order) != len(set(order)):
        raise ValueError("need positive labels and unique results")

    def dcg(grades):
        return sum(
            (2**grade - 1) / math.log2(i + 2) for i, grade in enumerate(grades[:5])
        )

    return {
        "hit1": float(bool(order) and order[0] in gold),
        "recall3": len(set(order[:3]) & set(gold)) / len(gold),
        "mrr5": next((1 / i for i, key in enumerate(order[:5], 1) if key in gold), 0.0),
        "ndcg5": dcg([gold.get(d, 0) for d in order])
        / dcg(sorted(gold.values(), reverse=True)),
    }


def paired(diffs, n=2000):
    rng = random.Random(17)
    samples = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return {
        "delta": round(mean(diffs), 5),
        "interval": [round(samples[int(q * (n - 1))], 5) for q in (0.025, 0.975)],
    }


def validate(cache, docs, queries):
    if (
        cache["inputs"] != inputs(docs, queries)
        or cache["scores"].keys() != queries.keys()
    ):
        raise ValueError("cache input mismatch, rerun encode.py")
    for row in cache["scores"].values():
        if row.keys() != docs.keys() or any(
            type(s) not in (int, float) or not math.isfinite(s) or abs(s) > 1.00001
            for s in row.values()
        ):
            raise ValueError("bad score matrix")


def evaluate(cache):
    docs, queries = load()
    validate(cache, docs, queries)
    bm = BM25(docs)
    rows = {}
    for qid, q in queries.items():
        lexical = bm.search(q["text"])
        dense = rank(cache["scores"][qid])
        orders = {"bm25": lexical, "bge": dense, "rrf": fuse(lexical, dense)}
        rows[qid] = {
            key: {"top5": order[:5], **metrics(order, q["gold"])}
            for key, order in orders.items()
        }
    summary = {}
    for group in ["all", *sorted({q["group"] for q in queries.values()})]:
        subset = [
            row
            for key, row in rows.items()
            if group == "all" or queries[key]["group"] == group
        ]
        summary[group] = {"queries": len(subset)}
        for method in ("bm25", "bge", "rrf"):
            summary[group][method] = {
                m: round(mean(row[method][m] for row in subset), 5)
                for m in ("hit1", "recall3", "mrr5", "ndcg5")
            }
    diffs = [row["rrf"]["ndcg5"] - row["bge"]["ndcg5"] for row in rows.values()]
    return {"summary": summary, "rrf_minus_bge_ndcg5": paired(diffs), "per_query": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "results/bge.json")
    parser.add_argument("--inspect", metavar="QUERY_ID")
    args = parser.parse_args()
    report = evaluate(json.loads(args.cache.read_text(encoding="utf-8")))
    if args.inspect:
        docs, queries = load()
        if args.inspect not in queries:
            parser.error("unknown query")
        q = queries[args.inspect]
        print(q["text"])
        for method, row in report["per_query"][args.inspect].items():
            print(method)
            for key in row["top5"]:
                print(f"  [{q['gold'].get(key, 0)}] {key} {docs[key]}")
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
