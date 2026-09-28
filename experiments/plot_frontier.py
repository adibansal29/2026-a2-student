"""
experiments/plot_frontier.py -- clean nDCG@10 against mean retention for one
or more λ sweeps (one point per λ), so feedback variants can be compared at
matched robustness: a curve further up and to the right is strictly better.
Experiment-only (matplotlib).

Usage:
    python -m experiments.plot_frontier --out runs/figures/frontier.png \\
        "plain RM3=runs/bench/part3_final_sweep/results.jsonl@fb_terms=10" \\
        "robust RM3=runs/bench/p4_final_sweep/results.jsonl"
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiments.bench import aggregate  # noqa: E402
from experiments.compare import load_results  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("series", nargs="+", help='"label=path[@key=value,...]"')
    parser.add_argument("--out", default="runs/figures/frontier.png")
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for spec in args.series:
        label, _, rest = spec.partition("=")
        path, _, filter_text = rest.partition("@")
        filters = {}
        for item in filter(None, filter_text.split(",")):
            key, _, value = item.partition("=")
            filters[key] = json.loads(value)
        points = []
        for result in load_results(path):
            if all(result["config"].get(k) == v for k, v in filters.items()):
                agg = aggregate(result)
                points.append((agg["mean_retention"], agg["B_ndcg"], result["config"]["fb_lambda"]))
        points.sort()
        ax.plot([p[0] for p in points], [p[1] for p in points], marker="o", label=label)
        for x, y, lam in points:
            ax.annotate(f"{lam:g}", (x, y), textcoords="offset points", xytext=(3, 3), fontsize=7)
    ax.set_xlabel("mean retention over all noise conditions")
    ax.set_ylabel("nDCG@10, clean seed")
    ax.set_title("Clean accuracy vs robustness (labels: λ)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
