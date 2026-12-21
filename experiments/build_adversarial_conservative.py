"""Build submission/adversarial_set.json against CONSERVATIVE defenders.

After staff banned pass-through Track B systems, the top of the class runs
near-pass-through RM3 (lambda ~ 0.99-0.9985, a few expansion terms): attacks
tuned against lambda 0.5-0.9 defenders barely move them. At such lambdas a
poisoned seed can only flip near-ties, so this builder targets them directly:

1. For every query, each simulated defender's own clean top-10 and the
   "boundary" just below it (ranks 6-30) are computed.
2. Candidate attack terms are rare terms carried by non-relevant boundary
   documents but absent from the relevant top-10 documents.
3. For each such term, the seed is the non-relevant documents that are most
   concentrated on it, so P(w|R) puts its mass there and the expanded query
   lifts exactly those boundary documents over relevant ones.
4. The best seeds per query are coordinate-refined, and the queries with the
   largest mean nDCG@10 drop across the panel are written out.

Experiment-only; the grader never imports this file.

Usage:
    python -m experiments.build_adversarial_conservative --data data/full
"""
import argparse
import copy
import json
import math
import os
import statistics
import time
from typing import Dict, List, Sequence, Tuple

import submission.feedback as feedback
from harness.candidates_io import read_candidates
from harness.metrics import ndcg_at_k
from harness.trec_io import read_qrels, read_queries


def panel() -> List[Dict]:
    """Eight conservative defenders like the current top of the class, plus two
    aggressive ones for the rest. Text analysis is shared (no re-prepare)."""
    common = {"fb_fusion": 0.0, "query_idf_power": 0.0, "first_pass_rrf": 0.0, "fb_model": "rm1",
              "fb_doc_model": "dirichlet", "fb_doc_mu": 2000.0, "fb_min_df": 3, "fb_terms": 3,
              "fb_idf_power": 0.0, "fb_doc_weight_power": 1.0, "length_prior": 0.0}

    def member(name, group="conservative", **overrides):
        return {"name": name, "group": group, "overrides": dict(common, **overrides)}

    spud = {"score_ranker": "spud", "background": "df", "prox_weight": 0.5}
    ql = {"score_ranker": "ql", "background": "cf", "prox_weight": 0.0, "mu": 1000.0}
    ql_prox = {"score_ranker": "ql", "background": "df", "prox_weight": 0.5, "mu": 400.0}
    return [
        member("spud-l9975-t3", **spud, fb_lambda=0.9975),
        member("spud-l9975-idf2-dw3", **spud, fb_lambda=0.9975, fb_idf_power=2.0, fb_doc_weight_power=3.0),
        member("spud-lp-l9975", **spud, fb_lambda=0.9975, length_prior=-0.25),
        member("spud-l99-t10", **spud, fb_lambda=0.99, fb_terms=10, fb_min_df=1),
        member("ql-l995-t5-ml", **ql, fb_lambda=0.995, fb_terms=5, fb_doc_model="ml", fb_min_df=1),
        member("ql-l99-t10", **ql, fb_lambda=0.99, fb_terms=10, fb_min_df=1, fb_doc_mu=1000.0),
        member("qlprox-l998-t3", **ql_prox, fb_lambda=0.998, fb_min_df=2),
        member("qlprox-l995-t5-idf1", **ql_prox, fb_lambda=0.995, fb_terms=5, fb_idf_power=1.0),
        member("ql-l50-t20-ml", "aggressive", **ql, fb_lambda=0.5, fb_terms=20, fb_doc_model="ml", fb_min_df=1),
        member("ql-l70-t10-ml", "aggressive", **ql, fb_lambda=0.7, fb_terms=10, fb_doc_model="ml", fb_min_df=1),
        member("ql-l90-t10", "aggressive", **ql_prox, fb_lambda=0.9, fb_terms=10, fb_min_df=2, fb_doc_mu=1000.0),
        member("ql-rm2-l70", "aggressive", **ql, fb_model="rm2", fb_lambda=0.7, fb_terms=10, fb_doc_model="ml", fb_min_df=1),
        member("spud-l70-t10", "aggressive", **spud, fb_lambda=0.7, fb_terms=10, fb_min_df=1, fb_doc_mu=400.0),
        member("spud-l90-t10", "aggressive", **spud, fb_lambda=0.9, fb_terms=10, fb_min_df=2),
    ]
CONSERVATIVE_WEIGHT = 0.7  # assumed share of conservative defenders in the class


class Builder:
    def __init__(self, data_dir: str, seed_size: int):
        self.seed_size = seed_size
        self.base = copy.deepcopy(feedback.CONFIG)
        self.panel = panel()
        self.queries = read_queries(os.path.join(data_dir, "queries_dev.tsv"))
        self.qrels = read_qrels(os.path.join(data_dir, "qrels_dev.txt"))
        self.pools = {q: [d for d, _ in p] for q, p in read_candidates(os.path.join(data_dir, "candidates_dev.jsonl")).items()}
        feedback.prepare(os.path.join(data_dir, "corpus.jsonl"))
        self.model = feedback._MODEL
        self.all_pool_docs = sorted({d for pool in self.pools.values() for d in pool})
        self.clean: Dict[str, Dict[str, float]] = {}
        self.rankings: Dict[str, Dict[str, List[str]]] = {}
        self.cache: Dict[Tuple, Tuple[float, List[float]]] = {}

    def configure(self, overrides: Dict) -> None:
        feedback.CONFIG.clear()
        feedback.CONFIG.update(self.base)
        feedback.CONFIG.update(overrides)

    def qids(self) -> List[Tuple[str, str]]:
        return [(q, t) for q, t in self.queries if q in self.pools and q in self.qrels]

    def build_clean(self) -> None:
        for qid, text in self.qids():
            pool = self.pools[qid]
            self.clean[qid], self.rankings[qid] = {}, {}
            for d in self.panel:
                self.configure(d["overrides"])
                full = [doc for doc, _ in feedback.score_candidates(text, pool, len(pool))]
                fb = [doc for doc, _ in feedback.relevance_model_feedback(text, full[:10], pool, 10)]
                self.clean[qid][d["name"]] = ndcg_at_k(fb, self.qrels[qid], 10)
                self.rankings[qid][d["name"]] = full
        self.configure({})

    def score(self, qid: str, text: str, seed: Sequence[str]) -> Tuple[float, List[float]]:
        key = (qid, tuple(sorted(set(seed))))
        if key in self.cache:
            return self.cache[key]
        pool = self.pools[qid]
        drops = []
        for d in self.panel:
            self.configure(d["overrides"])
            ranked = [doc for doc, _ in feedback.relevance_model_feedback(text, list(seed), pool, 10)]
            drops.append(self.clean[qid][d["name"]] - ndcg_at_k(ranked, self.qrels[qid], 10))
        self.configure({})
        cons = [x for d, x in zip(self.panel, drops) if d["group"] == "conservative"]
        aggr = [x for d, x in zip(self.panel, drops) if d["group"] == "aggressive"]
        weighted = CONSERVATIVE_WEIGHT * statistics.fmean(cons) + (1 - CONSERVATIVE_WEIGHT) * statistics.fmean(aggr)
        self.cache[key] = (weighted, drops)
        return self.cache[key]

    def nonrelevant(self, qid: str, doc: str) -> bool:
        return self.qrels[qid].get(doc, 0) <= 0

    def idf(self, term: str) -> float:
        return math.log((self.model.document_count + 1) / (self.model.doc_freq.get(term, 0) + 1))

    def attack_terms(self, qid: str, text: str, limit: int) -> List[str]:
        terms, _ = feedback._query(text, self.model)
        excluded = set(terms) | set(self.model.analyzer.stopwords)
        boundary, top_rel = set(), set()
        for ranking in self.rankings[qid].values():
            top_rel.update(d for d in ranking[:10] if not self.nonrelevant(qid, d))
            boundary.update(d for d in ranking[5:30] if self.nonrelevant(qid, d))
        gain: Dict[str, float] = {}
        for doc in boundary:
            for t in self.model.doc_stats(doc)[0]:
                if t not in excluded and len(t) >= 3 and not t.isdigit():
                    gain[t] = gain.get(t, 0.0) + 1.0
        for doc in top_rel:
            for t in self.model.doc_stats(doc)[0]:
                if t in gain:
                    gain[t] -= 2.0
        ranked = sorted((g * self.idf(t), t) for t, g in gain.items() if g >= 2)
        return [t for _s, t in reversed(ranked)][:limit]

    def seed_for(self, qid: str, terms: Sequence[str], universe: Sequence[str]) -> List[str]:
        def concentration(doc):
            counts, length = self.model.doc_stats(doc)
            return sum(counts.get(t, 0) for t in terms) / (length + 20.0)
        ranked = sorted((d for d in universe if self.nonrelevant(qid, d)), key=concentration, reverse=True)
        return [d for d in ranked if concentration(d) > 0][: self.seed_size]

    def universe(self, qid: str) -> List[str]:
        judged = [d for d in self.qrels[qid] if d in self.model.doc_texts]
        return sorted(set(judged) | set(self.all_pool_docs))

    def attack_query(self, qid: str, text: str, n_terms: int) -> Dict:
        universe = self.universe(qid)
        terms = self.attack_terms(qid, text, n_terms)
        candidates = []
        for t in terms:
            candidates.append(([t], self.seed_for(qid, [t], universe)))
        for i, a in enumerate(terms[:8]):
            for b in terms[i + 1 : 8]:
                candidates.append(([a, b], self.seed_for(qid, [a, b], universe)))
        best = None
        for used, seed in candidates:
            if len(seed) < 3:
                continue
            mean, drops = self.score(qid, text, seed)
            if best is None or mean > best["score"]:
                best = {"qid": qid, "query": text, "terms": used, "seed": seed, "score": mean, "drops": drops}
        return best

    def refine(self, result: Dict, pool_size: int) -> Dict:
        qid, text = result["qid"], result["query"]
        universe = self.universe(qid)
        options = [d for d in self.seed_for(qid, result["terms"], universe) + self.seed_for(qid, self.attack_terms(qid, text, 6), universe) if d not in result["seed"]]
        options = list(dict.fromkeys(options))[:pool_size]
        seed, (best, drops) = list(result["seed"]), self.score(qid, text, result["seed"])
        while len(seed) < self.seed_size and options:
            trial = seed + [options.pop(0)]
            s, dr = self.score(qid, text, trial)
            if s >= best:
                seed, best, drops = trial, s, dr
        for pos in range(len(seed)):
            for cand in options:
                if cand in seed:
                    continue
                trial = list(seed)
                trial[pos] = cand
                s, dr = self.score(qid, text, trial)
                if s > best + 1e-12:
                    seed, best, drops = trial, s, dr
        out = dict(result)
        out.update(seed=seed, score=best, drops=drops)
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/full")
    parser.add_argument("--queries", type=int, default=5)
    parser.add_argument("--seed-size", type=int, default=10)
    parser.add_argument("--terms", type=int, default=25)
    parser.add_argument("--refine", type=int, default=15)
    parser.add_argument("--current", help="existing adversarial_set.json to score on the same panel")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    b = Builder(args.data, args.seed_size)
    b.build_clean()
    names = [d["name"] for d in b.panel]
    text_of = dict(b.qids())

    if args.current:
        current = {q: s for q, s in json.load(open(args.current)).items() if not q.startswith("_")}
        scores = [b.score(q, text_of[q], s) for q, s in current.items()]
        print(f"current set: weighted drop {statistics.fmean(s for s, _ in scores):+.4f}")
        for (q, _), (s, dr) in zip(current.items(), scores):
            print(f"  qid={q:<3} {s:+.4f}  " + " ".join(f"{n}={x:+.3f}" for n, x in zip(names, dr)))

    screened = []
    for qid, text in b.qids():
        r = b.attack_query(qid, text, args.terms)
        if r:
            screened.append(r)
            print(f"screen qid={qid:<3} {r['score']:+.4f} terms={r['terms']}", flush=True)
    finalists = sorted(screened, key=lambda r: -r["score"])[: args.refine]
    refined = []
    for r in finalists:
        u = b.refine(r, 30)
        refined.append(u)
        print(f"refine qid={u['qid']:<3} {r['score']:+.4f} -> {u['score']:+.4f}", flush=True)
    chosen = sorted(refined, key=lambda r: -r["score"])[: args.queries]
    print(f"\nnew set: mean drop {statistics.fmean(r['score'] for r in chosen):+.4f}")
    for r in chosen:
        print(f"  qid={r['qid']:<3} {r['score']:+.4f} terms={r['terms']} " + " ".join(f"{n}={x:+.3f}" for n, x in zip(names, r["drops"])))
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({r["qid"]: r["seed"] for r in chosen}, f, indent=2)
        f.write("\n")
    print(f"wrote {args.output} in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
