"""
experiments/compare.py -- paired comparison of two configs saved by
experiments/bench.py: mean per-query difference, wins / ties / losses, and a
two-sided paired randomization test. With ~50 topics, differences of a
point or so of nDCG@10 are often noise; check before believing one.

Usage:
    python -m experiments.compare runs/bench/a/results.jsonl runs/bench/b/results.jsonl --metric B_ndcg
    python -m experiments.compare runs/bench/grid/results.jsonl --a "mu=1000" --b "mu=2000" --metric A_ndcg
"""
import argparse
import json
import random
from typing import Dict, List, Optional, Sequence


def load_results(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pick(results: List[Dict], name: Optional[str]) -> Dict:
    if name is None:
        if len(results) != 1:
            raise SystemExit(f"file has {len(results)} configs; choose one with --a/--b: {[r['name'] for r in results]}")
        return results[0]
    matches = [r for r in results if r["name"] == name]
    if not matches:
        raise SystemExit(f"no config named {name!r}; available: {[r['name'] for r in results]}")
    return matches[0]


def per_query_values(result: Dict, metric: str, qids: Sequence[str]) -> List[float]:
    return [result["per_query"].get(q, {}).get(metric, 0.0) for q in qids]


def paired_randomization_test(a: Sequence[float], b: Sequence[float], trials: int = 10000, seed: int = 0) -> float:
    """Two-sided p-value for mean(a - b) != 0, flipping the sign of each
    per-query difference at random."""
    diffs = [x - y for x, y in zip(a, b)]
    observed = abs(sum(diffs))
    rng = random.Random(seed)
    hits = 0
    for _ in range(trials):
        total = sum(d if rng.random() < 0.5 else -d for d in diffs)
        if abs(total) >= observed - 1e-12:
            hits += 1
    return (hits + 1) / (trials + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file_a")
    parser.add_argument("file_b", nargs="?", help="defaults to file_a")
    parser.add_argument("--a", help="config name in file_a")
    parser.add_argument("--b", help="config name in file_b")
    parser.add_argument("--metric", default="B_ndcg", help="per-query key, e.g. A_ndcg, B_ndcg, practice50_ndcg")
    parser.add_argument("--trials", type=int, default=10000)
    args = parser.parse_args()

    result_a = pick(load_results(args.file_a), args.a)
    result_b = pick(load_results(args.file_b or args.file_a), args.b)
    qids = sorted(set(result_a["eval_qids"]) | set(result_b["eval_qids"]))
    a = per_query_values(result_a, args.metric, qids)
    b = per_query_values(result_b, args.metric, qids)
    wins = sum(x > y for x, y in zip(a, b))
    losses = sum(x < y for x, y in zip(a, b))
    p_value = paired_randomization_test(a, b, trials=args.trials)
    print(f"{args.metric} over {len(qids)} queries")
    print(f"  A {result_a['name']}: {sum(a) / len(a):.4f}")
    print(f"  B {result_b['name']}: {sum(b) / len(b):.4f}")
    print(f"  A - B = {(sum(a) - sum(b)) / len(a):+.4f}; wins/ties/losses {wins}/{len(a) - wins - losses}/{losses}; p = {p_value:.4f}")


if __name__ == "__main__":
    main()
