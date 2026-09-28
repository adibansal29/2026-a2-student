"""
experiments/fusion_probe.py -- does the first-pass order add anything to
score_candidates()? (experiment-only)

Sweeps CONFIG["first_pass_rrf"], the weight w of the first-pass order in
score_candidates()' reciprocal rank fusion (Cormack, Clarke & Buettcher,
SIGIR 2009):

    RRF(D) = 1 / (k + rank_ours(D)) + w / (k + rank_first_pass(D))

w = 0 is plain score_candidates(); large w approaches the first-pass order.
Each w is compared with w = 0 by wins / losses and a paired randomization
test over queries.

Usage:
    python -m experiments.fusion_probe --data data/full
    python -m experiments.fusion_probe --data data/full --candidates data/full/proxy_bm25_top100.jsonl --set prox_weight=0
"""
import argparse
import json
import os
import random
import statistics

import submission.feedback as fb
from harness.candidates_io import read_candidates
from harness.metrics import average_precision, ndcg_at_k
from harness.trec_io import read_qrels, read_queries


def paired_p_value(a, b, trials=10000, seed=0):
    """Two-sided paired randomization test on per-query differences."""
    diffs = [x - y for x, y in zip(a, b)]
    observed = abs(sum(diffs))
    rng = random.Random(seed)
    hits = sum(abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - 1e-12 for _ in range(trials))
    return hits / trials


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/full")
    parser.add_argument("--candidates")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--weights", default="0,0.1,0.25,0.5,1,2,1000")
    args = parser.parse_args()

    for item in args.set:
        key, _, value = item.partition("=")
        if key not in fb.CONFIG:
            raise SystemExit(f"unknown CONFIG key {key!r}")
        fb.CONFIG[key] = json.loads(value)
    queries = read_queries(os.path.join(args.data, "queries_dev.tsv"))
    qrels = read_qrels(os.path.join(args.data, "qrels_dev.txt"))
    pools = read_candidates(args.candidates or os.path.join(args.data, "candidates_dev.jsonl"))
    fb.prepare(os.path.join(args.data, "corpus.jsonl"))
    runs = [(qid, text, [d for d, _score in pools[qid]]) for qid, text in queries if qid in pools and qid in qrels]

    base = None
    for weight in (float(w) for w in args.weights.split(",")):
        fb.CONFIG["first_pass_rrf"] = weight
        ndcg, ap = {}, {}
        for qid, text, pool in runs:
            top = [d for d, _score in fb.score_candidates(text, pool, 10)]
            ndcg[qid] = ndcg_at_k(top, qrels[qid], 10)
            ap[qid] = average_precision(top, qrels[qid])
        if base is None:
            base = ndcg
        wins = sum(ndcg[q] > base[q] + 1e-12 for q in ndcg)
        losses = sum(ndcg[q] < base[q] - 1e-12 for q in ndcg)
        p = paired_p_value([ndcg[q] for q in base], [base[q] for q in base]) if wins + losses else 1.0
        print(
            f"w={weight:<7g} nDCG@10 {statistics.fmean(ndcg.values()):.4f}  MAP@10 {statistics.fmean(ap.values()):.4f}"
            f"  W/L vs first w: {wins}/{losses}  p={p:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
