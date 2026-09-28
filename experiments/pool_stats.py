"""
experiments/pool_stats.py -- quality of a candidate pool's own order.

Prints nDCG@10 / MAP@10 of the first-pass ranking exactly as given in the
candidates file, the pool's recall (share of judged-relevant documents that
are in the pool at all) and the number of relevant documents per query, so
reranker scores can be read against the ranking they start from.

Usage:
    python -m experiments.pool_stats --data data/full
    python -m experiments.pool_stats --data data/full --candidates data/full/proxy_bm25_top100.jsonl
"""
import argparse
import os
import statistics

from harness.candidates_io import read_candidates
from harness.metrics import average_precision, ndcg_at_k
from harness.trec_io import read_qrels


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/full")
    parser.add_argument("--candidates")
    parser.add_argument("--qrels")
    args = parser.parse_args()

    qrels = read_qrels(args.qrels or os.path.join(args.data, "qrels_dev.txt"))
    pools = read_candidates(args.candidates or os.path.join(args.data, "candidates_dev.jsonl"))
    ndcg, ap, recall, n_rel, size = [], [], [], [], []
    for qid, judged in qrels.items():
        ranked = [doc_id for doc_id, _score in pools.get(qid, [])]
        relevant = {d for d, rel in judged.items() if rel > 0}
        ndcg.append(ndcg_at_k(ranked, judged, 10))
        ap.append(average_precision(ranked[:10], judged))
        recall.append(len(relevant & set(ranked)) / len(relevant) if relevant else 0.0)
        n_rel.append(len(relevant))
        size.append(len(ranked))
    print(f"queries {len(qrels)}, pool size mean {statistics.fmean(size):.1f}")
    print(f"first-pass order: nDCG@10 {statistics.fmean(ndcg):.4f}, MAP@10 {statistics.fmean(ap):.4f}")
    print(f"pool recall {statistics.fmean(recall):.4f}; relevant per query mean {statistics.fmean(n_rel):.1f}, median {statistics.median(n_rel)}")


if __name__ == "__main__":
    main()
