"""
experiments/frontier.py -- compare feedback configurations at matched
robustness. For each config: clean nDCG@10 (B), practice / mean / min
retention, and ΔB, its clean nDCG minus the baseline curve's clean nDCG
interpolated at the same retention (baseline = a λ sweep of plain RM3).
ΔB > 0 means the config pushes the clean-vs-robust frontier outward rather
than just sliding along it. Reported at matched mean retention (ΔB_mean) and
at matched worst-condition retention (ΔB_min). Experiment-only.

Usage:
    python -m experiments.frontier --baseline runs/bench/part3_final_sweep/results.jsonl \\
        --baseline-filter fb_terms=10 "runs/bench/p4_*/results.jsonl"
"""
import argparse
import glob
import json
from typing import Dict, List, Tuple

from experiments.bench import aggregate
from experiments.compare import load_results


def _curve(points: List[Tuple[float, float]]):
    points = sorted(points)

    def at(x: float) -> float:
        if x <= points[0][0]:
            return points[0][1]
        if x >= points[-1][0]:
            return points[-1][1]
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            if x0 <= x <= x1:
                return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        return points[-1][1]

    return at


def _matches(config: Dict, filters: Dict) -> bool:
    return all(config.get(k) == v for k, v in filters.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="+", help="results.jsonl files or glob patterns")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--baseline-filter", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--top", type=int, default=0, help="only print the best N by ΔB_mean")
    args = parser.parse_args()

    filters = {}
    for item in args.baseline_filter:
        key, _, value = item.partition("=")
        filters[key] = json.loads(value)
    baseline = [aggregate(r) for r in load_results(args.baseline) if _matches(r["config"], filters)]
    at_mean = _curve([(a["mean_retention"], a["B_ndcg"]) for a in baseline])
    at_min = _curve([(a["min_retention"], a["B_ndcg"]) for a in baseline])

    rows = []
    for pattern in args.results:
        for path in sorted(glob.glob(pattern)):
            tag = path.replace("\\", "/").split("/")[-2]
            for result in load_results(path):
                agg = aggregate(result)
                rows.append(
                    (
                        agg["B_ndcg"] - at_mean(agg["mean_retention"]),
                        agg["B_ndcg"] - at_min(agg["min_retention"]),
                        f"{tag}: {result['name']}",
                        agg,
                    )
                )
    rows.sort(key=lambda row: -row[0])
    if args.top:
        rows = rows[: args.top]
    print(f"{'A':>6} {'B':>6} {'prac':>6} {'mean':>6} {'min':>6} {'ΔB_mean':>8} {'ΔB_min':>8}  config")
    for d_mean, d_min, name, agg in rows:
        print(
            f"{agg['A_ndcg']:.4f} {agg['B_ndcg']:.4f} {agg.get('practice_retention', 0):.3f} "
            f"{agg['mean_retention']:.3f} {agg['min_retention']:.3f} {d_mean:+8.4f} {d_min:+8.4f}  {name}"
        )


if __name__ == "__main__":
    main()
