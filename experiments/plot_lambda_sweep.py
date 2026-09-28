"""
experiments/plot_lambda_sweep.py -- the report's required figure: nDCG@10 vs
λ (fb_lambda, the RM3 weight on the original query) with a clean seed and at
the highest practice noise level (50%), one line per fb_terms value, plus
mean retention across all noise conditions. Reads a bench results file.
Experiment-only (matplotlib).

Usage:
    python -m experiments.plot_lambda_sweep runs/bench/part3_final_sweep/results.jsonl --out runs/figures/lambda_sweep.png
"""
import argparse
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiments.bench import aggregate  # noqa: E402
from experiments.compare import load_results  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results")
    parser.add_argument("--out", default="runs/figures/lambda_sweep.png")
    args = parser.parse_args()

    series = defaultdict(list)
    no_feedback = None
    for result in load_results(args.results):
        agg = aggregate(result)
        config = result["config"]
        series[config["fb_terms"]].append(
            (config["fb_lambda"], agg["B_ndcg"], agg["practice50_ndcg"], agg["mean_retention"])
        )
        no_feedback = agg["A_ndcg"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    panels = [
        (1, "nDCG@10, clean seed (0% noise)"),
        (2, "nDCG@10, 50% practice noise"),
        (3, "Mean retention over all noise conditions"),
    ]
    for ax, (column, title) in zip(axes, panels):
        for fb_terms, points in sorted(series.items()):
            points.sort()
            ax.plot([p[0] for p in points], [p[column] for p in points], marker="o", label=f"{fb_terms} terms")
        if column < 3:
            ax.axhline(no_feedback, color="grey", linestyle="--", label="no feedback (QL)")
        else:
            ax.axhline(1.0, color="grey", linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("λ (weight on original query)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("nDCG@10")
    axes[0].legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
