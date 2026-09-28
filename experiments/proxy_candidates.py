"""
experiments/proxy_candidates.py -- stand-in candidate pools built by our own
first-pass retrievers (BM25 and Dirichlet query likelihood over the whole
corpus). Used until the official data/full/candidates_dev.jsonl is released,
and afterwards to check that tuning transfers across candidate generators.
Experiment-only: needs numpy + scipy and is never run by the grader.

Usage:
    python -m experiments.proxy_candidates --data data/full
    python -m experiments.proxy_candidates --data data/full --models bm25 --depths 100,1000 --k1 0.9 --b 0.4

Writes <data>/proxy_<model>_top<depth>.jsonl in the candidates_dev.jsonl
format, and prints each pool's recall of judged-relevant documents plus the
first-pass ranking's own nDCG@10.
"""
import argparse
import json
import os
import time
from array import array
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
from scipy import sparse

from harness.candidates_io import write_candidates
from harness.metrics import ndcg_at_k
from harness.trec_io import read_qrels, read_queries
from submission.lm_utils import tokenize

MODELS = ("bm25", "ql")


class FirstPass:
    """Whole-corpus term-count matrix with BM25 and Dirichlet-QL scorers."""

    def __init__(self, corpus_path: str):
        vocab: Dict[str, int] = {}
        doc_ids: List[str] = []
        indptr = array("q", [0])
        indices = array("i")
        counts = array("i")
        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                doc_ids.append(obj["doc_id"])
                for term, count in Counter(tokenize(obj["text"])).items():
                    indices.append(vocab.setdefault(term, len(vocab)))
                    counts.append(count)
                indptr.append(len(indices))

        csr = sparse.csr_matrix(
            (
                np.frombuffer(counts, dtype=np.int32).astype(np.float64),
                np.frombuffer(indices, dtype=np.int32),
                np.frombuffer(indptr, dtype=np.int64),
            ),
            shape=(len(doc_ids), len(vocab)),
        )
        self.doc_ids = doc_ids
        self.vocab = vocab
        self.n_docs = len(doc_ids)
        self.doc_len = np.asarray(csr.sum(axis=1)).ravel()
        self.avg_doc_len = self.doc_len.mean()
        self.csc = csr.tocsc()
        self.df = np.diff(self.csc.indptr)
        self.cf = np.asarray(self.csc.sum(axis=0)).ravel()
        self.collection_len = self.doc_len.sum()

    def _postings(self, term_id: int) -> Tuple[np.ndarray, np.ndarray]:
        start, end = self.csc.indptr[term_id], self.csc.indptr[term_id + 1]
        return self.csc.indices[start:end], self.csc.data[start:end]

    def _query_terms(self, query: str) -> List[Tuple[int, int]]:
        return [(self.vocab[t], qtf) for t, qtf in Counter(tokenize(query)).items() if t in self.vocab]

    def bm25(self, query: str, k1: float, b: float) -> np.ndarray:
        scores = np.zeros(self.n_docs)
        norm = k1 * (1.0 - b + b * self.doc_len / self.avg_doc_len)
        for term_id, qtf in self._query_terms(query):
            rows, tf = self._postings(term_id)
            df = self.df[term_id]
            idf = np.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            scores[rows] += qtf * idf * tf * (k1 + 1.0) / (tf + norm[rows])
        return scores

    def ql(self, query: str, mu: float) -> np.ndarray:
        scores = np.zeros(self.n_docs)
        log_denominator = np.log(self.doc_len + mu)
        for term_id, qtf in self._query_terms(query):
            background = mu * self.cf[term_id] / self.collection_len
            scores += qtf * (np.log(background) - log_denominator)
            rows, tf = self._postings(term_id)
            scores[rows] += qtf * (np.log(tf + background) - np.log(background))
        return scores


def top_k(scores: np.ndarray, depth: int) -> np.ndarray:
    depth = min(depth, len(scores))
    idx = np.argpartition(-scores, depth - 1)[:depth]
    return idx[np.lexsort((idx, -scores[idx]))]


def pool_stats(pools: Dict[str, List[Tuple[str, float]]], qrels: Dict[str, Dict[str, int]]) -> Tuple[float, float]:
    recalls, ndcgs = [], []
    for qid, qrels_q in qrels.items():
        ids = [doc_id for doc_id, _score in pools.get(qid, [])]
        relevant = {doc_id for doc_id, rel in qrels_q.items() if rel > 0}
        if relevant:
            recalls.append(len(relevant.intersection(ids)) / len(relevant))
        ndcgs.append(ndcg_at_k(ids, qrels_q, 10))
    return sum(recalls) / len(recalls), sum(ndcgs) / len(ndcgs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/full")
    parser.add_argument("--models", default="bm25,ql", help=f"comma list from {MODELS}")
    parser.add_argument("--depths", default="100,1000")
    parser.add_argument("--k1", type=float, default=0.9)
    parser.add_argument("--b", type=float, default=0.4)
    parser.add_argument("--mu", type=float, default=1000.0)
    args = parser.parse_args()

    models = args.models.split(",")
    unknown = [m for m in models if m not in MODELS]
    if unknown:
        raise SystemExit(f"unknown model(s) {unknown}; choose from {MODELS}")
    depths = sorted(int(d) for d in args.depths.split(","))

    queries = read_queries(os.path.join(args.data, "queries_dev.tsv"))
    qrels = read_qrels(os.path.join(args.data, "qrels_dev.txt"))

    t0 = time.perf_counter()
    first_pass = FirstPass(os.path.join(args.data, "corpus.jsonl"))
    print(f"Indexed {first_pass.n_docs} docs / {len(first_pass.vocab)} terms in {time.perf_counter() - t0:.1f}s")

    for model in models:
        ranked: Dict[str, List[Tuple[str, float]]] = {}
        for qid, text in queries:
            scores = first_pass.bm25(text, args.k1, args.b) if model == "bm25" else first_pass.ql(text, args.mu)
            ranked[qid] = [(first_pass.doc_ids[i], float(scores[i])) for i in top_k(scores, depths[-1])]
        for depth in depths:
            pools = {qid: pairs[:depth] for qid, pairs in ranked.items()}
            out_path = os.path.join(args.data, f"proxy_{model}_top{depth}.jsonl")
            write_candidates(out_path, pools)
            recall, ndcg = pool_stats(pools, qrels)
            print(f"{model} top-{depth}: relevant-doc recall {recall:.3f}, first-pass nDCG@10 {ndcg:.4f} -> {out_path}")


if __name__ == "__main__":
    main()
