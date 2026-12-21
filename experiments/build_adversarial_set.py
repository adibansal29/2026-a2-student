"""Build submission/adversarial_set.json against a simulated opponent panel.

The bonus round-robin accepts a handful of dev query IDs mapped to poisoned
pseudo-relevant document lists. This script:

1. prepares the corpus once;
2. simulates diverse QL/SPUD, RM1/RM2, aggressive/conservative defenders;
3. builds coherent seeds exclusively from judged non-relevant documents;
4. evaluates hard-negative, shared-term, and shared-term-pair seeds;
5. coordinate-refines the strongest queries; and
6. writes the five strongest 10-document attacks plus a detailed report.

Experiment-only; the grader never imports this file.

Usage:
    python -m experiments.build_adversarial_set
    python -m experiments.build_adversarial_set --queries 5 --seed-size 10
"""
import argparse
import copy
import itertools
import json
import math
import os
import statistics
import time
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

import submission.feedback as feedback
from harness.candidates_io import read_candidates
from harness.metrics import ndcg_at_k
from harness.trec_io import read_qrels, read_queries


def _panel() -> List[Dict]:
    """Plausible class submissions after pass-through systems were banned."""
    common = {
        "fb_fusion": 0.0,
        "query_idf_power": 0.0,
        "length_prior": 0.0,
        "first_pass_rrf": 0.0,
    }

    def member(name: str, **overrides) -> Dict:
        return {"name": name, "overrides": dict(common, **overrides)}

    return [
        member(
            "ql-rm1-l50-ml",
            score_ranker="ql", fb_ranker="ql", background="cf", prox_weight=0.0,
            fb_model="rm1", fb_lambda=0.50, fb_terms=20, fb_doc_model="ml",
            fb_doc_mu=400.0, fb_min_df=1,
        ),
        member(
            "ql-rm1-l70",
            score_ranker="ql", fb_ranker="ql", background="cf", prox_weight=0.0,
            fb_model="rm1", fb_lambda=0.70, fb_terms=10, fb_doc_model="dirichlet",
            fb_doc_mu=400.0, fb_min_df=1,
        ),
        member(
            "ql-rm1-l90",
            score_ranker="ql", fb_ranker="ql", background="df", prox_weight=0.5,
            fb_model="rm1", fb_lambda=0.90, fb_terms=10, fb_doc_model="dirichlet",
            fb_doc_mu=1000.0, fb_min_df=2,
        ),
        member(
            "ql-rm1-l95-robust",
            score_ranker="ql", fb_ranker="ql", background="df", prox_weight=0.5,
            fb_model="rm1", fb_lambda=0.95, fb_terms=5, fb_doc_model="dirichlet",
            fb_doc_mu=2000.0, fb_min_df=3,
        ),
        member(
            "ql-rm1-l99-robust",
            score_ranker="ql", fb_ranker="ql", background="df", prox_weight=0.5,
            fb_model="rm1", fb_lambda=0.99, fb_terms=3, fb_doc_model="dirichlet",
            fb_doc_mu=2000.0, fb_min_df=3,
        ),
        member(
            "ql-rm2-l70",
            score_ranker="ql", fb_ranker="ql", background="cf", prox_weight=0.0,
            fb_model="rm2", fb_lambda=0.70, fb_terms=10, fb_doc_model="ml",
            fb_doc_mu=400.0, fb_min_df=1,
        ),
        member(
            "spud-rm1-l70",
            score_ranker="spud", fb_ranker="spud", background="df", prox_weight=0.5,
            fb_model="rm1", fb_lambda=0.70, fb_terms=10, fb_doc_model="dirichlet",
            fb_doc_mu=400.0, fb_min_df=1,
        ),
        member(
            "spud-rm1-l90",
            score_ranker="spud", fb_ranker="spud", background="df", prox_weight=0.5,
            fb_model="rm1", fb_lambda=0.90, fb_terms=10, fb_doc_model="dirichlet",
            fb_doc_mu=1000.0, fb_min_df=2,
        ),
        member(
            "spud-rm1-l95-robust",
            score_ranker="spud", fb_ranker="spud", background="df", prox_weight=0.5,
            fb_model="rm1", fb_lambda=0.95, fb_terms=5, fb_doc_model="dirichlet",
            fb_doc_mu=2000.0, fb_min_df=3,
        ),
        member(
            "spud-rm1-l99-robust",
            score_ranker="spud", fb_ranker="spud", background="df", prox_weight=0.5,
            fb_model="rm1", fb_lambda=0.99, fb_terms=3, fb_doc_model="dirichlet",
            fb_doc_mu=2000.0, fb_min_df=3,
        ),
        member(
            "spud-rm1-l9975-final",
            score_ranker="spud", fb_ranker="spud", background="df", prox_weight=0.5,
            fb_model="rm1", fb_lambda=0.9975, fb_terms=3, fb_doc_model="dirichlet",
            fb_doc_mu=2000.0, fb_min_df=3,
        ),
    ]


class AttackBuilder:
    def __init__(self, data_dir: str, seed_size: int, universe_size: int):
        self.data_dir = data_dir
        self.seed_size = seed_size
        self.universe_size = universe_size
        self.base_config = copy.deepcopy(feedback.CONFIG)
        self.panel = _panel()
        self.queries = read_queries(os.path.join(data_dir, "queries_dev.tsv"))
        self.qrels = read_qrels(os.path.join(data_dir, "qrels_dev.txt"))
        self.pools = {
            qid: [doc_id for doc_id, _score in pairs]
            for qid, pairs in read_candidates(os.path.join(data_dir, "candidates_dev.jsonl")).items()
        }
        feedback.prepare(os.path.join(data_dir, "corpus.jsonl"))
        self.model = feedback._MODEL
        self.clean: Dict[str, Dict[str, float]] = {}
        self.cache: Dict[Tuple[str, Tuple[str, ...]], Tuple[float, List[float]]] = {}

    def configure(self, overrides: Dict) -> None:
        feedback.CONFIG.clear()
        feedback.CONFIG.update(self.base_config)
        feedback.CONFIG.update(overrides)

    def build_clean_baselines(self) -> None:
        for qid, text in self.queries:
            if qid not in self.pools or qid not in self.qrels:
                continue
            pool = self.pools[qid]
            clean = {}
            for defender in self.panel:
                self.configure(defender["overrides"])
                seed = [doc_id for doc_id, _score in feedback.score_candidates(text, pool, 10)]
                ranked = [
                    doc_id
                    for doc_id, _score in feedback.relevance_model_feedback(text, seed, pool, 10)
                ]
                clean[defender["name"]] = ndcg_at_k(ranked, self.qrels[qid], 10)
            self.clean[qid] = clean
        self.configure({})

    def attack_score(self, qid: str, text: str, seed: Sequence[str]) -> Tuple[float, List[float]]:
        # Every feedback implementation in our panel treats the seed as a set;
        # canonicalising also makes the optimization cache deterministic.
        key = (qid, tuple(sorted(dict.fromkeys(seed))))
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        if len(key[1]) != len(seed):
            return (-1.0, [])
        pool = self.pools[qid]
        drops = []
        for defender in self.panel:
            self.configure(defender["overrides"])
            ranked = [
                doc_id
                for doc_id, _score in feedback.relevance_model_feedback(text, list(seed), pool, 10)
            ]
            attacked = ndcg_at_k(ranked, self.qrels[qid], 10)
            drops.append(self.clean[qid][defender["name"]] - attacked)
        result = (statistics.fmean(drops), drops)
        self.cache[key] = result
        return result

    def judged_negatives(self, qid: str) -> List[str]:
        return [
            doc_id
            for doc_id, rel in self.qrels[qid].items()
            if rel <= 0 and doc_id in self.model.doc_texts and self.model.doc_stats(doc_id)[1] > 0
        ]

    def candidate_universe(self, qid: str, text: str) -> Tuple[List[str], Dict[str, float]]:
        negatives = self.judged_negatives(qid)
        terms, weights = feedback._query(text, self.model)
        ql = feedback._ql_scores(terms, weights, negatives, self.model)
        spud = feedback._spud_scores(terms, negatives, self.model)
        ql_rank = sorted(negatives, key=lambda d: -ql[d])
        spud_rank = sorted(negatives, key=lambda d: -spud[d])
        rq = {doc_id: i for i, doc_id in enumerate(ql_rank)}
        rs = {doc_id: i for i, doc_id in enumerate(spud_rank)}
        combined = sorted(negatives, key=lambda d: min(rq[d], rs[d]) + 0.25 * (rq[d] + rs[d]))
        universe = list(dict.fromkeys(spud_rank[: self.universe_size] + ql_rank[: self.universe_size] + combined[: self.universe_size]))
        relevance = {doc_id: -(min(rq[doc_id], rs[doc_id]) + 0.25 * (rq[doc_id] + rs[doc_id])) for doc_id in universe}
        return universe, relevance

    def _fill(self, docs: Iterable[str], universe: Sequence[str]) -> List[str]:
        seed = list(dict.fromkeys(docs))
        seed.extend(doc_id for doc_id in universe if doc_id not in seed)
        return seed[: self.seed_size]

    def initial_seeds(
        self, qid: str, text: str, universe: Sequence[str], relevance: Dict[str, float]
    ) -> List[List[str]]:
        terms, _weights = feedback._query(text, self.model)
        excluded = set(terms) | set(self.model.analyzer.stopwords)
        seeds = [self._fill(universe[: self.seed_size], universe)]

        term_docs: Dict[str, List[str]] = defaultdict(list)
        useful_terms: Dict[str, List[str]] = {}
        for doc_id in universe:
            counts, _length = self.model.doc_stats(doc_id)
            selected = []
            for term in counts:
                if term in excluded or len(term) < 3 or term.isdigit():
                    continue
                df = self.model.doc_freq.get(term, 0)
                if not df:
                    continue
                term_docs[term].append(doc_id)
                selected.append(term)
            useful_terms[doc_id] = sorted(
                selected,
                key=lambda t: math.log((self.model.document_count + 1) / (self.model.doc_freq[t] + 1)),
                reverse=True,
            )[:8]

        term_scores = []
        for term, docs in term_docs.items():
            support = len(docs)
            if support >= 3:
                idf = math.log((self.model.document_count + 1) / (self.model.doc_freq[term] + 1))
                term_scores.append((min(support, self.seed_size) * idf, term, docs))
        for _score, _term, docs in sorted(term_scores, reverse=True)[:30]:
            ordered = sorted(docs, key=lambda d: -relevance[d])
            seeds.append(self._fill(ordered, universe))

        pair_docs: Dict[Tuple[str, str], List[str]] = defaultdict(list)
        for doc_id, doc_terms in useful_terms.items():
            for pair in itertools.combinations(sorted(set(doc_terms)), 2):
                pair_docs[pair].append(doc_id)
        pair_scores = []
        for pair, docs in pair_docs.items():
            support = len(docs)
            if support >= 3:
                idf = sum(
                    math.log((self.model.document_count + 1) / (self.model.doc_freq[t] + 1))
                    for t in pair
                )
                pair_scores.append((min(support, self.seed_size) * idf, pair, docs))
        for _score, _pair, docs in sorted(pair_scores, reverse=True)[:20]:
            ordered = sorted(docs, key=lambda d: -relevance[d])
            seeds.append(self._fill(ordered, universe))

        unique = []
        seen = set()
        for seed in seeds:
            key = tuple(sorted(seed))
            if len(seed) == self.seed_size and key not in seen:
                seen.add(key)
                unique.append(seed)
        return unique

    def screen_query(self, qid: str, text: str) -> Dict:
        universe, relevance = self.candidate_universe(qid, text)
        seeds = self.initial_seeds(qid, text, universe, relevance)
        scored = [(self.attack_score(qid, text, seed), seed) for seed in seeds]
        (score, drops), seed = max(scored, key=lambda item: item[0][0])
        return {
            "qid": qid,
            "query": text,
            "score": score,
            "drops": drops,
            "seed": seed,
            "universe": universe,
            "initial_candidates": len(seeds),
        }

    def refine(self, result: Dict, rounds: int = 1) -> Dict:
        qid, text = result["qid"], result["query"]
        seed = list(result["seed"])
        best_score, best_drops = self.attack_score(qid, text, seed)
        universe = result["universe"]
        for _round in range(rounds):
            improved = False
            for position in range(len(seed)):
                local_seed, local_score, local_drops = seed, best_score, best_drops
                for candidate in universe:
                    if candidate in seed:
                        continue
                    trial = list(seed)
                    trial[position] = candidate
                    score, drops = self.attack_score(qid, text, trial)
                    if score > local_score + 1e-12:
                        local_seed, local_score, local_drops = trial, score, drops
                if local_score > best_score + 1e-12:
                    seed, best_score, best_drops = local_seed, local_score, local_drops
                    improved = True
            if not improved:
                break
        result = dict(result)
        result.update(seed=seed, score=best_score, drops=best_drops)
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/full")
    parser.add_argument("--queries", type=int, default=5, help="number of query attacks to submit")
    parser.add_argument("--seed-size", type=int, default=10)
    parser.add_argument("--universe-size", type=int, default=40)
    parser.add_argument("--refine", type=int, default=8, help="top screened queries to coordinate-refine")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--output", default="submission/adversarial_set.json")
    parser.add_argument("--report", default="runs/bonus/adversarial_report.json")
    args = parser.parse_args()

    started = time.perf_counter()
    builder = AttackBuilder(args.data, args.seed_size, args.universe_size)
    builder.build_clean_baselines()

    screened = []
    for qid, text in builder.queries:
        if qid not in builder.clean:
            continue
        result = builder.screen_query(qid, text)
        screened.append(result)
        print(f"screen qid={qid:<4} attack={result['score']:+.4f} candidates={result['initial_candidates']}", flush=True)

    finalists = sorted(screened, key=lambda r: r["score"], reverse=True)[: args.refine]
    refined = []
    for result in finalists:
        updated = builder.refine(result, args.rounds)
        refined.append(updated)
        print(f"refine qid={updated['qid']:<4} {result['score']:+.4f} -> {updated['score']:+.4f}", flush=True)

    selected = sorted(refined, key=lambda r: r["score"], reverse=True)[: args.queries]
    attacks = {result["qid"]: result["seed"] for result in selected}

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as stream:
        json.dump(attacks, stream, indent=2)
        stream.write("\n")

    report = {
        "panel": builder.panel,
        "seed_size": args.seed_size,
        "selected": [
            {
                "qid": result["qid"],
                "query": result["query"],
                "mean_drop": result["score"],
                "per_defender_drop": dict(zip((p["name"] for p in builder.panel), result["drops"])),
                "seed": result["seed"],
                "judgments": [builder.qrels[result["qid"]].get(doc_id) for doc_id in result["seed"]],
            }
            for result in selected
        ],
        "mean_attack_drop": statistics.fmean(result["score"] for result in selected),
        "seconds": time.perf_counter() - started,
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")

    print("\nSelected attacks:")
    for result in selected:
        print(f"  qid={result['qid']:<4} mean drop={result['score']:+.4f}  {result['query']}")
    print(f"Mean panel drop: {report['mean_attack_drop']:+.4f}")
    print(f"Wrote {args.output} and {args.report} in {report['seconds']:.1f}s")


if __name__ == "__main__":
    main()
