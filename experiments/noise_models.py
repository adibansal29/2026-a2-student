"""
experiments/noise_models.py -- seed perturbations for stress-testing
relevance_model_feedback() beyond the public practice recipe
(harness/noise_injection.py). The grading recipe is undisclosed, so the bench
checks robustness across several kinds of contamination rather than one:

  practice25/50   exactly what harness/run_harness.py does (one draw per query)
  uniform<p>      the public recipe at fraction p, averaged over several draws
  hardneg_fp<p>   fraction p replaced by the judged non-relevant pool docs the
                  first-pass retriever ranked highest ("plausible but wrong")
  hardneg_ql<p>   same, but ranked by our own score_candidates() -- the worst
                  case for query-likelihood weighting of seed docs
  firstpass       the seed is the first-pass top-k instead of ours (a seed
                  "built from a different reference ranking")
  corpus<p>       fraction p replaced by random corpus docs outside the pool

Hard negatives need the dev qrels, so they exist for local testing only.
"""
import random
from typing import Callable, Dict, List

from harness.noise_injection import perturb_pseudo_relevant_set, stable_seed, sweep


class NoiseContext:
    """Everything a condition needs for one query. ql_ranking and corpus_ids
    are callables so they are only computed when a condition asks."""

    def __init__(self, qid, pool, seed, qrels, draws, ql_ranking, corpus_ids):
        self.qid = qid
        self.pool = pool
        self.seed = seed
        self.qrels = qrels
        self.draws = draws
        self.ql_ranking = ql_ranking
        self.corpus_ids = corpus_ids
        self._practice = None

    def practice(self) -> Dict[float, List[str]]:
        if self._practice is None:
            self._practice = dict(sweep(self.seed, self.pool, seed=stable_seed(self.qid, base_seed=0)))
        return self._practice


def _replace_positions(seed: List[str], replacements: List[str], fraction: float, rng: random.Random) -> List[str]:
    n_replace = min(round(len(seed) * fraction), len(replacements))
    out = list(seed)
    for pos, doc_id in zip(rng.sample(range(len(seed)), n_replace), replacements):
        out[pos] = doc_id
    return out


def _hard_negatives(ranking: List[str], ctx: NoiseContext) -> List[str]:
    in_seed = set(ctx.seed)
    judged = [d for d in ranking if d not in in_seed and d in ctx.qrels and ctx.qrels[d] <= 0]
    unjudged = [d for d in ranking if d not in in_seed and d not in ctx.qrels]
    return judged + unjudged


def practice(level: float):
    return lambda ctx: [ctx.practice()[level]]


def uniform(fraction: float):
    def make(ctx):
        return [
            perturb_pseudo_relevant_set(ctx.seed, ctx.pool, fraction, random.Random(stable_seed(ctx.qid, 1000 + draw)))
            for draw in range(ctx.draws)
        ]
    return make


def hard_negatives(fraction: float, by_ql: bool):
    def make(ctx):
        ranking = ctx.ql_ranking() if by_ql else ctx.pool
        rng = random.Random(stable_seed(ctx.qid, 2000))
        return [_replace_positions(ctx.seed, _hard_negatives(ranking, ctx), fraction, rng)]
    return make


def first_pass(ctx):
    return [list(ctx.pool[: len(ctx.seed)])]


def corpus_noise(fraction: float):
    def make(ctx):
        in_pool = set(ctx.pool)
        ids = ctx.corpus_ids()
        n_replace = round(len(ctx.seed) * fraction)
        variants = []
        for draw in range(ctx.draws):
            rng = random.Random(stable_seed(ctx.qid, 3000 + draw))
            if len(ids) - len(in_pool) <= n_replace * 10:
                outside = [d for d in ids if d not in in_pool]
                noise = rng.sample(outside, min(n_replace, len(outside)))
            else:
                noise = []
                while len(noise) < n_replace:
                    doc_id = ids[rng.randrange(len(ids))]
                    if doc_id not in in_pool and doc_id not in noise:
                        noise.append(doc_id)
            variants.append(_replace_positions(ctx.seed, noise, fraction, rng))
        return variants
    return make


CONDITIONS: Dict[str, Callable[[NoiseContext], List[List[str]]]] = {
    "practice25": practice(0.25),
    "practice50": practice(0.5),
    **{f"uniform{round(p * 100)}": uniform(p) for p in (0.1, 0.25, 0.5, 0.75, 1.0)},
    **{f"hardneg_fp{round(p * 100)}": hard_negatives(p, by_ql=False) for p in (0.25, 0.5, 1.0)},
    **{f"hardneg_ql{round(p * 100)}": hard_negatives(p, by_ql=True) for p in (0.25, 0.5, 1.0)},
    "firstpass": first_pass,
    "corpus50": corpus_noise(0.5),
}

DEFAULT_CONDITIONS = [
    "practice25",
    "practice50",
    "uniform25",
    "uniform50",
    "uniform75",
    "hardneg_fp50",
    "hardneg_ql50",
    "hardneg_fp100",
    "firstpass",
    "corpus50",
]
