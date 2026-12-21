"""
experiments/report_sweep.py -- every number and the figure used in the report.

Runs, on one dev set and candidate pool:
  * the lambda sweep (RM3 weight on the original query) for three systems --
    the required multinomial QL + RM3, SPUD + RM3 with the same feedback
    settings, and the final conservative RM3 -- with a clean seed and with
    25% / 50% / 100% of the seed replaced by random pool documents
    (harness/noise_injection.py), plus an all-hard-negative seed;
  * the Track A ablation, one row per development phase.
Writes <out>/lambda_sweep.json, <out>/phases.json and, with matplotlib,
<fig>/lambda_sweep.pdf. Experiment-only; the grader never runs this.

Usage:
    python -m experiments.report_sweep --data data/full --out runs/report --fig report/figures
"""
import argparse
import json
import os

from experiments.bench import Bench, Dataset, aggregate

LAMBDAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.9975, 1.0]
CONDITIONS = ["practice25", "practice50", "uniform100", "hardneg_fp100"]

TEXTBOOK_RM3 = {"fb_model": "rm1", "fb_terms": 10, "fb_min_df": 1, "fb_doc_model": "dirichlet", "fb_doc_mu": 400.0,
                "fb_idf_power": 0.0, "fb_doc_weight_power": 1.0}
QL = {"score_ranker": "ql", "smoothing": "dirichlet", "mu": 400.0, "background": "cf", "prox_weight": 0.0, "length_prior": 0.0}
FINAL_MODEL = {"score_ranker": "spud", "prox_weight": 0.5, "length_prior": -0.25}
SYSTEMS = {
    "ql_rm3": dict(QL, **TEXTBOOK_RM3),  # required: multinomial Dirichlet QL + RM3
    "spud_rm3": dict(FINAL_MODEL, **TEXTBOOK_RM3),  # same RM3 on the final document model
    "final": dict(FINAL_MODEL),  # submitted feedback settings (3 consensus terms)
}

PHASES = [
    ("shipped baseline (Dirichlet QL, mu 1500, no analysis)",
     {"stemmer": "none", "split_alnum": False, "fold_accents": False, "query_stopwords": False,
      "score_ranker": "ql", "background": "cf", "mu": 1500.0, "prox_weight": 0.0, "length_prior": 0.0}),
    ("tuned unigram QL (Porter, query stopwords, mu 400)", dict(QL)),
    ("+ df background + MinDist proximity", dict(QL, background="df", prox_weight=0.5)),
    ("SPUD-dir document model + MinDist", {"score_ranker": "spud", "prox_weight": 0.5, "length_prior": 0.0}),
    ("+ document length prior (final)", dict(FINAL_MODEL)),
]


def summary(result):
    agg = aggregate(result)
    row = {"A_ndcg": agg["A_ndcg"], "A_map": agg["A_map"], "B_ndcg": agg["B_ndcg"]}
    row.update({c: agg[f"{c}_ndcg"] for c in result["conditions"]})
    pq = result["per_query"]
    row["B_wins"] = sum(1 for r in pq.values() if r["B_ndcg"] > r["A_ndcg"] + 1e-12)
    row["B_losses"] = sum(1 for r in pq.values() if r["B_ndcg"] < r["A_ndcg"] - 1e-12)
    return row


def plot(sweep, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {"ql_rm3": "QL + RM3 (10 terms)", "spud_rm3": "SPUD + RM3 (10 terms)", "final": "SPUD + robust RM3 (3 terms)"}
    styles = [("B_ndcg", "0% noise (clean)", "-", "o"), ("practice50", "50% noise", "--", "s"), ("uniform100", "100% noise", ":", "^")]
    xs = list(range(len(LAMBDAS)))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.9), sharey=True)
    for ax, (name, title) in zip(axes, labels.items()):
        rows = sweep[name]
        for key, label, ls, marker in styles:
            ax.plot(xs, [rows[str(l)][key] for l in LAMBDAS], ls, marker=marker, ms=3.2, lw=1.2, label=label)
        ax.axhline(rows["1.0"]["A_ndcg"], color="0.55", lw=0.9, label="no feedback (Track A)")
        ax.set_title(title, fontsize=9)
        ax.set_xticks(xs)
        ax.set_xticklabels([("%g" % l) for l in LAMBDAS], rotation=60, fontsize=6.5)
        ax.set_xlabel(r"$\lambda$ (weight on the original query)", fontsize=8)
        ax.tick_params(axis="y", labelsize=7.5)
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("nDCG@10 (dev)", fontsize=8)
    axes[0].legend(fontsize=7, loc="lower right", frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/full")
    parser.add_argument("--out", default="runs/report")
    parser.add_argument("--fig", default="report/figures")
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--replot", action="store_true", help="only redraw the figure from <out>/lambda_sweep.json")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.replot:
        with open(os.path.join(args.out, "lambda_sweep.json")) as f:
            plot(json.load(f)["results"], os.path.join(args.fig, "lambda_sweep.pdf"))
        return

    ds = Dataset(*(os.path.join(args.data, f) for f in ("corpus.jsonl", "queries_dev.tsv", "qrels_dev.txt", "candidates_dev.jsonl")))
    bench = Bench(ds, CONDITIONS, draws=args.draws)
    sweep = {}
    for name, overrides in SYSTEMS.items():
        sweep[name] = {}
        for lam in LAMBDAS:
            sweep[name][str(lam)] = summary(bench.evaluate(dict(overrides, fb_lambda=lam)))
            print(name, lam, {k: round(v, 4) for k, v in sweep[name][str(lam)].items()}, flush=True)
    with open(os.path.join(args.out, "lambda_sweep.json"), "w") as f:
        json.dump({"lambdas": LAMBDAS, "conditions": CONDITIONS, "systems": SYSTEMS, "results": sweep}, f, indent=1)

    phases = []
    for label, overrides in PHASES[1:] + PHASES[:1]:  # the baseline last: it needs its own prepare()
        row = summary(bench.evaluate(overrides))
        phases.append({"label": label, **row})
        print(label, {k: round(v, 4) for k, v in row.items()}, flush=True)
    with open(os.path.join(args.out, "phases.json"), "w") as f:
        json.dump(phases[-1:] + phases[:-1], f, indent=1)
    try:
        plot(sweep, os.path.join(args.fig, "lambda_sweep.pdf"))
    except ImportError:
        print("matplotlib not installed; skipped the figure")


if __name__ == "__main__":
    main()
