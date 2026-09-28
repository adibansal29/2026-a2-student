"""
experiments/bench.py -- evaluation bench for submission/feedback.py.

For one config or a grid of configs, runs every query through
score_candidates() (Track A), relevance_model_feedback() with the clean seed
(Track B), and relevance_model_feedback() with a matrix of perturbed seeds
(Track C proxies, see experiments/noise_models.py). Per-query metrics are
saved so configs can be cross-validated here or significance-tested later
with experiments/compare.py. Experiment-only; the grader never runs this.

Overrides are applied to submission.feedback.CONFIG (unknown keys are an
error). If the submission defines PREPARE_KEYS, prepare() is re-run whenever
one of those keys changes between configs.

Retention for a condition is (mean nDCG@10 under that condition) / (clean
nDCG@10), unclamped so gains under noise stay visible; practice_retention is
exactly the harness's clamped practice ratio.

Usage:
    python -m experiments.bench --data data/full --candidates data/full/proxy_bm25_top100.jsonl
    python -m experiments.bench --data data/full --candidates data/full/proxy_bm25_top100.jsonl \\
        --grid mu=500,1000,2000 --conditions none --cv-folds 5 --objective A --out runs/bench/mu
"""
import argparse
import csv
import itertools
import json
import os
import random
import statistics
import time
from typing import Callable, Dict, List, Optional, Sequence

from experiments.noise_models import CONDITIONS, DEFAULT_CONDITIONS, NoiseContext
from harness.candidates_io import read_candidates
from harness.leaderboard import retention_ratio
from harness.metrics import average_precision, ndcg_at_k
from harness.run_harness import _validate_and_sort_results
from harness.trec_io import read_qrels, read_queries

PRACTICE_CONDITIONS = ("practice25", "practice50")

OBJECTIVES: Dict[str, Callable[[Dict], float]] = {
    "A": lambda agg: agg["A_ndcg"],
    "A_map": lambda agg: agg["A_map"],
    "B": lambda agg: agg["B_ndcg"],
    "retention": lambda agg: agg.get("mean_retention", 0.0),
    "B_x_ret": lambda agg: agg["B_ndcg"] * min(1.0, agg.get("mean_retention", 0.0)),
}


class Dataset:
    def __init__(self, corpus_path: str, queries_path: str, qrels_path: str, candidates_path: str):
        self.corpus_path = corpus_path
        self.queries = read_queries(queries_path)
        self.qrels = read_qrels(qrels_path)
        self.pools = {qid: [d for d, _score in pairs] for qid, pairs in read_candidates(candidates_path).items()}
        self._corpus_ids: Optional[List[str]] = None

    def corpus_ids(self) -> List[str]:
        if self._corpus_ids is None:
            ids = []
            with open(self.corpus_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        ids.append(json.loads(line)["doc_id"])
            self._corpus_ids = ids
        return self._corpus_ids


class Bench:
    def __init__(self, dataset: Dataset, conditions: Sequence[str], prf_depth: int = 10, draws: int = 5):
        import submission.feedback as feedback

        unknown = [c for c in conditions if c not in CONDITIONS]
        if unknown:
            raise KeyError(f"unknown condition(s) {unknown}; choose from {sorted(CONDITIONS)}")
        self.fb = feedback
        self.ds = dataset
        self.conditions = list(conditions)
        self.prf_depth = prf_depth
        self.draws = draws
        self.base_config = dict(feedback.CONFIG)
        self._prepared_key = None
        self.prepare_seconds: Optional[float] = None

    def _configure(self, overrides: Dict) -> None:
        unknown = sorted(set(overrides) - set(self.base_config))
        if unknown:
            raise KeyError(f"unknown CONFIG key(s) {unknown}; known: {sorted(self.base_config)}")
        self.fb.CONFIG.clear()
        self.fb.CONFIG.update(self.base_config)
        self.fb.CONFIG.update(overrides)
        prepare_keys = sorted(getattr(self.fb, "PREPARE_KEYS", ()))
        key = tuple((k, json.dumps(self.fb.CONFIG[k], sort_keys=True)) for k in prepare_keys)
        if key != self._prepared_key:
            t0 = time.perf_counter()
            self.fb.prepare(self.ds.corpus_path)
            self.prepare_seconds = time.perf_counter() - t0
            self._prepared_key = key

    def evaluate(self, overrides: Dict) -> Dict:
        self._configure(overrides)
        timings: Dict[str, List[float]] = {"score_candidates": [], "relevance_model_feedback": []}
        errors: List[str] = []
        per_query = {}
        for qid, text in self.ds.queries:
            if qid in self.ds.pools and qid in self.ds.qrels:
                per_query[qid] = self._evaluate_query(qid, text, self.ds.pools[qid], timings, errors)
        return {
            "name": config_name(overrides),
            "overrides": overrides,
            "config": dict(self.fb.CONFIG),
            "prf_depth": self.prf_depth,
            "draws": self.draws,
            "conditions": self.conditions,
            "prepare_seconds": self.prepare_seconds,
            "max_ms": {fn: 1000 * max(ts, default=0.0) for fn, ts in timings.items()},
            "mean_ms": {fn: 1000 * statistics.fmean(ts) if ts else 0.0 for fn, ts in timings.items()},
            "n_errors": len(errors),
            "errors": errors[:5],
            "eval_qids": sorted(self.ds.qrels),
            "per_query": per_query,
        }

    def _evaluate_query(self, qid, text, pool, timings, errors) -> Dict[str, float]:
        fb, qrels_q, valid = self.fb, self.ds.qrels[qid], set(pool)

        def call(fn_name, args, k, label):
            t0 = time.perf_counter()
            try:
                results = _validate_and_sort_results(getattr(fb, fn_name)(*args), qid, k, valid)
            except Exception as exc:  # scored as a miss, like the grader does
                errors.append(f"{label} qid={qid}: {type(exc).__name__}: {exc}")
                results = []
            timings[fn_name].append(time.perf_counter() - t0)
            return [doc_id for doc_id, _score in results]

        record = {}
        top = call("score_candidates", (text, pool, 10), 10, "A")
        record["A_ndcg"] = ndcg_at_k(top, qrels_q, 10)
        record["A_map"] = average_precision(top[:10], qrels_q)
        seed = call("score_candidates", (text, pool, self.prf_depth), self.prf_depth, "seed")
        clean = call("relevance_model_feedback", (text, seed, pool, 10), 10, "B")
        record["B_ndcg"] = ndcg_at_k(clean, qrels_q, 10)
        record["B_map"] = average_precision(clean[:10], qrels_q)

        cache = {}

        def ql_ranking():
            if "ranking" not in cache:
                cache["ranking"] = call("score_candidates", (text, pool, len(pool)), len(pool), "ql_ranking")
            return cache["ranking"]

        ctx = NoiseContext(qid, pool, seed, qrels_q, self.draws, ql_ranking, self.ds.corpus_ids)
        for cond in self.conditions:
            scores = [
                ndcg_at_k(call("relevance_model_feedback", (text, variant, pool, 10), 10, cond), qrels_q, 10)
                for variant in CONDITIONS[cond](ctx)
            ]
            record[f"{cond}_ndcg"] = statistics.fmean(scores) if scores else 0.0
        return record


def config_name(overrides: Dict) -> str:
    return ",".join(f"{k}={v}" for k, v in overrides.items()) or "base"


def aggregate(result: Dict, qids: Optional[Sequence[str]] = None) -> Dict:
    """Means over `qids` (default: every qrels query, missing ones count 0,
    matching harness.metrics.evaluate_run) plus per-condition retention."""
    qids = result["eval_qids"] if qids is None else qids
    per_query = result["per_query"]
    keys = sorted({k for rec in per_query.values() for k in rec})
    agg: Dict = {k: sum(per_query.get(q, {}).get(k, 0.0) for q in qids) / len(qids) for k in keys}
    clean = agg.get("B_ndcg", 0.0)
    agg["gain"] = clean - agg.get("A_ndcg", 0.0)
    retention = {c: (agg[f"{c}_ndcg"] / clean if clean > 0 else 0.0) for c in result["conditions"]}
    agg["retention"] = retention
    if retention:
        agg["mean_retention"] = statistics.fmean(retention.values())
        agg["min_retention"] = min(retention.values())
    if all(c in retention for c in PRACTICE_CONDITIONS):
        agg["practice_retention"] = retention_ratio(clean, [agg[f"{c}_ndcg"] for c in PRACTICE_CONDITIONS])
    return agg


def cross_validate(results: List[Dict], objective: Callable[[Dict], float], folds: int, seed: int = 0):
    """Pick the best config on k-1 folds of queries, score it on the held-out
    fold. Returns (mean held-out objective, config picked per fold)."""
    qids = list(results[0]["eval_qids"])
    random.Random(seed).shuffle(qids)
    fold_qids = [qids[i::folds] for i in range(folds)]
    held_out, picks = [], []
    for i, test in enumerate(fold_qids):
        train = [q for j, fold in enumerate(fold_qids) if j != i for q in fold]
        best = max(results, key=lambda r: objective(aggregate(r, train)))
        picks.append(best["name"])
        held_out.append(objective(aggregate(best, test)))
    return statistics.fmean(held_out), picks


def _parse_value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _parse_assignments(items: List[str], multi: bool) -> Dict:
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not key or not sep:
            raise SystemExit(f"expected KEY=VALUE, got {item!r}")
        out[key] = [_parse_value(v) for v in value.split(",")] if multi else _parse_value(value)
    return out


def _resolve_conditions(spec: str) -> List[str]:
    if spec == "default":
        return list(DEFAULT_CONDITIONS)
    if spec == "all":
        return list(CONDITIONS)
    if spec == "none":
        return []
    return [c for c in spec.split(",") if c]


def _summary_row(result: Dict, agg: Dict) -> Dict:
    row = {
        "name": result["name"],
        "A_ndcg": agg["A_ndcg"],
        "A_map": agg["A_map"],
        "B_ndcg": agg["B_ndcg"],
        "B_map": agg["B_map"],
        "gain": agg["gain"],
        "practice_retention": agg.get("practice_retention"),
        "mean_retention": agg.get("mean_retention"),
        "min_retention": agg.get("min_retention"),
    }
    for cond, ret in agg["retention"].items():
        row[f"{cond}_ndcg"] = agg[f"{cond}_ndcg"]
        row[f"{cond}_ret"] = ret
    row.update(
        max_ms_score=result["max_ms"]["score_candidates"],
        max_ms_feedback=result["max_ms"]["relevance_model_feedback"],
        prepare_seconds=result["prepare_seconds"],
        n_errors=result["n_errors"],
        seconds=result.get("seconds"),
        overrides=json.dumps(result["overrides"], sort_keys=True),
    )
    return row


def _print_result(result: Dict, agg: Dict) -> None:
    def fmt(value):
        return "  -  " if value is None else f"{value:.3f}"

    print(
        f"{result['name']:<40} A {agg['A_ndcg']:.4f}/{agg['A_map']:.4f} | B {agg['B_ndcg']:.4f} "
        f"(gain {agg['gain']:+.4f}) | practice ret {fmt(agg.get('practice_retention'))} "
        f"| mean ret {fmt(agg.get('mean_retention'))} min {fmt(agg.get('min_retention'))} "
        f"| max ms {result['max_ms']['score_candidates']:.0f}/{result['max_ms']['relevance_model_feedback']:.0f} "
        f"| {result.get('seconds', 0):.0f}s"
    )
    if agg["retention"]:
        print("    " + ", ".join(f"{c} {r:.3f}" for c, r in agg["retention"].items()))
    for err in result["errors"]:
        print(f"    ERROR {err}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/full", help="dir with corpus.jsonl, queries_dev.tsv, qrels_dev.txt")
    parser.add_argument("--candidates", help="candidates file (default <data>/candidates_dev.jsonl)")
    parser.add_argument("--corpus")
    parser.add_argument("--queries")
    parser.add_argument("--qrels")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="fixed CONFIG override")
    parser.add_argument("--grid", action="append", default=[], metavar="KEY=V1,V2", help="swept CONFIG values")
    parser.add_argument("--conditions", default="default", help="comma list, or default / all / none")
    parser.add_argument("--draws", type=int, default=5, help="random draws per uniform / corpus condition")
    parser.add_argument("--prf-depth", type=int, default=10)
    parser.add_argument("--cv-folds", type=int, default=0)
    parser.add_argument("--objective", default="B", choices=sorted(OBJECTIVES))
    parser.add_argument("--out", help="directory for results.jsonl and summary.csv")
    args = parser.parse_args()

    dataset = Dataset(
        args.corpus or os.path.join(args.data, "corpus.jsonl"),
        args.queries or os.path.join(args.data, "queries_dev.tsv"),
        args.qrels or os.path.join(args.data, "qrels_dev.txt"),
        args.candidates or os.path.join(args.data, "candidates_dev.jsonl"),
    )
    bench = Bench(dataset, _resolve_conditions(args.conditions), prf_depth=args.prf_depth, draws=args.draws)

    fixed = _parse_assignments(args.set, multi=False)
    grid = _parse_assignments(args.grid, multi=True)
    configs = [dict(fixed, **dict(zip(grid, combo))) for combo in itertools.product(*grid.values())]

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        open(os.path.join(args.out, "results.jsonl"), "w").close()
    rows = []
    results = []
    for overrides in configs:
        t0 = time.perf_counter()
        result = bench.evaluate(overrides)
        result["seconds"] = time.perf_counter() - t0
        agg = aggregate(result)
        results.append(result)
        rows.append(_summary_row(result, agg))
        _print_result(result, agg)
        if args.out:
            with open(os.path.join(args.out, "results.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(result) + "\n")
            with open(os.path.join(args.out, "summary.csv"), "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

    if args.cv_folds > 1 and len(results) > 1:
        objective = OBJECTIVES[args.objective]
        score, picks = cross_validate(results, objective, args.cv_folds)
        best = max(results, key=lambda r: objective(aggregate(r)))
        print(f"\n{args.cv_folds}-fold CV on '{args.objective}': held-out {score:.4f}; picks per fold: {picks}")
        print(f"best on all queries: {best['name']} ({objective(aggregate(best)):.4f})")


if __name__ == "__main__":
    main()
