"""
experiments/prototype_proximity.py -- quick measurement of a sequential-
dependence-style proximity feature (Metzler & Croft, SIGIR 2005) on top of
the current score_candidates(), before deciding whether it is worth adding
to the submission. Experiment-only.

score(D) = w_t * QL(D) + w_o * Σ_i log P(#1(q_i q_i+1) | D) + w_u * Σ_i log P(#uwN(q_i q_i+1) | D)

Phrase counts use each candidate's term sequence with stopwords removed;
their background probability comes from the candidate pool itself (no
corpus-wide bigram statistics exist), Dirichlet-smoothed with the same mu.

Usage:
    python -m experiments.prototype_proximity --candidates data/full/proxy_bm25_top100.jsonl
"""
import argparse
import math
import statistics
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import submission.feedback as feedback
from experiments.bench import Dataset
from harness.metrics import ndcg_at_k


def sequence(doc_id: str) -> List[str]:
    model = feedback._MODEL
    return model.analyzer.terms(model.doc_texts.get(doc_id, ""), drop_stopwords=True)


def phrase_counts(seq: Sequence[str], pairs: Sequence[Tuple[str, str]], window: int) -> Tuple[Counter, Counter]:
    positions: Dict[str, List[int]] = {}
    for i, term in enumerate(seq):
        positions.setdefault(term, []).append(i)
    ordered, unordered = Counter(), Counter()
    for a, b in pairs:
        pa, pb = positions.get(a, []), positions.get(b, [])
        if not pa or not pb:
            continue
        pb_set = set(pb)
        ordered[(a, b)] = sum(1 for i in pa if i + 1 in pb_set)
        unordered[(a, b)] = sum(1 for i in pa for j in pb if i != j and abs(i - j) < window)
    return ordered, unordered


def rerank(query: str, pool: List[str], weights: Tuple[float, float, float], window: int, mu: float) -> List[str]:
    model = feedback._MODEL
    terms, _weights = feedback._query(query, model)
    pairs = list(zip(terms, terms[1:]))
    base = dict(feedback._ql_rerank(query, pool, len(pool), model))
    if not pairs or weights[1] == weights[2] == 0:
        return sorted(pool, key=lambda d: -base[d])
    seqs = {d: sequence(d) for d in pool}
    counts = {d: phrase_counts(seqs[d], pairs, window) for d in pool}
    total_len = sum(len(s) for s in seqs.values()) or 1
    background = {}
    for kind in (0, 1):
        for pair in pairs:
            background[(kind, pair)] = (sum(counts[d][kind][pair] for d in pool) + 0.5) / total_len
    scores = {}
    for d in pool:
        length = len(seqs[d])
        prox = [0.0, 0.0]
        for kind in (0, 1):
            for pair in pairs:
                p = (counts[d][kind][pair] + mu * background[(kind, pair)]) / (length + mu)
                prox[kind] += math.log(p)
        scores[d] = weights[0] * base[d] + weights[1] * prox[0] + weights[2] * prox[1]
    return sorted(pool, key=lambda d: -scores[d])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/full")
    parser.add_argument("--candidates", default="data/full/proxy_bm25_top100.jsonl")
    args = parser.parse_args()

    ds = Dataset(f"{args.data}/corpus.jsonl", f"{args.data}/queries_dev.tsv", f"{args.data}/qrels_dev.txt", args.candidates)
    feedback.CONFIG["query_filler"] = True
    feedback.prepare(ds.corpus_path)
    mu = feedback.CONFIG["mu"]
    settings = [((1.0, 0.0, 0.0), 8)] + [
        (w, n) for w in [(0.85, 0.10, 0.05), (0.9, 0.05, 0.05), (0.8, 0.1, 0.1), (0.7, 0.15, 0.15)] for n in (4, 8, 16)
    ]
    for weights, window in settings:
        ndcgs = [
            ndcg_at_k(rerank(text, ds.pools[qid], weights, window, mu)[:10], ds.qrels[qid], 10)
            for qid, text in ds.queries
            if qid in ds.pools and qid in ds.qrels
        ]
        print(f"weights={weights} window={window:<3} nDCG@10 {statistics.fmean(ndcgs):.4f}")


if __name__ == "__main__":
    main()
