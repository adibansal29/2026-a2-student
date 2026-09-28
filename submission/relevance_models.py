"""
submission/relevance_models.py -- relevance-model feedback (Lavrenko & Croft,
SIGIR 2001) on top of submission/language_model.py, plus switchable
robustness refinements from the query-drift literature.

Textbook pieces (F = the seed set, pseudo_relevant_doc_ids; Q = the query):

  document_weights  P(D|Q) ∝ P(Q|D) P(D) with a uniform prior P(D), i.e. each
                    seed document's query likelihood normalised over F
  rm1               P(w|R) ∝ Σ_{D∈F} P(w|D) P(D|Q)
  rm2               P(w|R) ∝ P(w) Π_{q∈Q} Σ_{D∈F} P(q|D) P(D|w),
                    P(D|w) = P(w|D) P(D) / P(w),  P(w) = Σ_{D∈F} P(w|D) P(D)
  rm3               P'(w) = λ P(w|Q) + (1 − λ) P(w|R), with P(w|R) cut to its
                    top-m terms and renormalised; λ = 1 is plain query
                    likelihood, λ = 0 ranks by the relevance model alone
  cross_entropy     score(D) = Σ_w P'(w) log P(w|D), which ranks exactly like
                    −KL(P' ‖ P(·|D))

Robustness refinements (FeedbackParams; each is off at its neutral value):

  doc_weight_power  P(D|Q) ∝ P(Q|D)^β: β > 1 concentrates the estimate on the
                    seed documents that match the query best
  coverage_power    × (share of distinct query terms D contains)^γ -- the
                    query-term co-occurrence idea of Mitra, Singhal & Buckley
                    (SIGIR 1998)
  centrality_power  × (mean cosine similarity of D to the other seed docs)^δ,
                    favouring the dominant topic of the seed (Lee, Croft &
                    Allan, SIGIR 2008; Kurland & Lee, SIGIR 2005)
  proximity_sigma   mixes into P(w|D) a positional estimate that counts each
                    occurrence of w by a Gaussian kernel of its distance to the
                    query-term occurrences (a light version of the positional
                    relevance model, Lv & Zhai, SIGIR 2010)
  com_power         × Com(w,F)^γ, Com(w,F) = Σ_D P(D|Q)·[w ∈ D]: terms backed
                    by more (and better) seed documents -- the DF / TF-SRS
                    effects of Clinchant & Gaussier (ICTIR 2013) and
                    Montazeralghaem et al. (SIGIR 2018, "RM3+ALL")
  idf_power         × log(|C| / cf(w))^α: the IDF effect RM3 lacks
  min_df            drop terms that occur in fewer than min_df seed documents
  bootstrap         average the relevance model over bootstrap resamples of
                    the seed and subtract bootstrap_risk × its standard
                    deviation (Collins-Thompson & Callan, SIGIR 2007)

rm1 / rm2 / rm3 and the helpers below take plain dictionaries so they can be
checked by hand (tests/test_relevance_models.py). The vocabulary of P(w|R)
is the set of terms that occur in the seed documents.
"""
import math
import random
import zlib
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence

from submission.language_model import LOG_FLOOR, CollectionModel, smoothed_prob

FEEDBACK_MODELS = ("rm1", "rm2", "none")
FEEDBACK_DOC_MODELS = ("ml", "dirichlet")


@dataclass(frozen=True)
class FeedbackParams:
    model: str = "rm1"
    lam: float = 0.7
    n_terms: int = 10
    doc_model: str = "dirichlet"
    doc_mu: float = 400.0  # Dirichlet prior of P(w|D) inside the relevance model
    exclude_stopwords: bool = True
    doc_weight_power: float = 1.0
    coverage_power: float = 0.0
    centrality_power: float = 0.0
    proximity_sigma: float = 0.0
    proximity_weight: float = 0.5
    com_power: float = 0.0
    idf_power: float = 0.0
    min_df: int = 1
    bootstrap: int = 0
    bootstrap_risk: float = 0.0
    smoothing: str = "dirichlet"
    mu: float = 400.0
    jm_lambda: float = 0.5


# ---------------------------------------------------------------------------
# Textbook relevance models
# ---------------------------------------------------------------------------
def normalize(weights: Mapping[str, float]) -> Dict[str, float]:
    total = sum(weights.values())
    return {key: value / total for key, value in weights.items()} if total > 0 else {}


def normalize_log_scores(log_scores: Mapping[str, float]) -> Dict[str, float]:
    """exp() and normalise, subtracting the maximum first (log-sum-exp) so
    very negative log scores do not underflow to zero."""
    if not log_scores:
        return {}
    best = max(log_scores.values())
    return normalize({key: math.exp(score - best) for key, score in log_scores.items()})


def document_weights(log_likelihoods: Mapping[str, float], power: float = 1.0) -> Dict[str, float]:
    """P(D|Q) ∝ P(Q|D)^power from log P(Q|D) (uniform document prior);
    power = 1 is the textbook RM1 weighting."""
    return normalize_log_scores({doc_id: power * score for doc_id, score in log_likelihoods.items()})


def rm1(p_w_given_d: Mapping[str, Mapping[str, float]], p_d_given_q: Mapping[str, float]) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for doc_id, weight in p_d_given_q.items():
        for term, p in p_w_given_d[doc_id].items():
            scores[term] = scores.get(term, 0.0) + weight * p
    return normalize(scores)


def rm2(
    p_w_given_d: Mapping[str, Mapping[str, float]],
    p_q_given_d: Mapping[str, Mapping[str, float]],
    query_terms: Sequence[str],
) -> Dict[str, float]:
    """p_q_given_d[D][q] must be a smoothed (non-zero) P(q|D) for every
    query term; repeated query terms contribute one factor each. With no
    query terms the product is empty and P(w|R) = P(w)."""
    docs = list(p_w_given_d)
    postings: Dict[str, List[tuple]] = {}
    for doc_id in docs:
        for term, p in p_w_given_d[doc_id].items():
            postings.setdefault(term, []).append((doc_id, p))

    log_scores: Dict[str, float] = {}
    for term, entries in postings.items():
        total = sum(p for _doc_id, p in entries)  # Σ_D P(w|D) = |F| P(w)
        if total <= 0:
            continue
        log_score = math.log(total / len(docs))
        for q in query_terms:
            s = sum(p_q_given_d[doc_id][q] * p / total for doc_id, p in entries)
            log_score += math.log(s) if s > 0 else LOG_FLOOR
        log_scores[term] = log_score
    return normalize_log_scores(log_scores)


def rm3(
    relevance_model: Mapping[str, float],
    query_terms: Sequence[str],
    lam: float,
    n_terms: int,
    query_weights: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """λ P(w|Q) + (1 − λ) P(w|R) over P(w|R)'s top n_terms (all if n_terms
    <= 0). Ties are broken by the term itself, so the cut is deterministic.
    query_weights (aligned with query_terms) gives a weighted P(w|Q)."""
    ranked = sorted(relevance_model.items(), key=lambda item: (-item[1], item[0]))
    truncated = normalize(dict(ranked[:n_terms] if n_terms > 0 else ranked))
    query_counts: Dict[str, float] = {}
    for i, term in enumerate(query_terms):
        query_counts[term] = query_counts.get(term, 0.0) + (query_weights[i] if query_weights is not None else 1.0)
    query_model = normalize(query_counts)
    if not truncated:
        return query_model
    if not query_model:
        return truncated
    expanded: Dict[str, float] = {}
    for term, p in query_model.items():
        expanded[term] = expanded.get(term, 0.0) + lam * p
    for term, p in truncated.items():
        expanded[term] = expanded.get(term, 0.0) + (1.0 - lam) * p
    return expanded


def cross_entropy_scores(
    expanded: Mapping[str, float],
    doc_ids: Sequence[str],
    model: CollectionModel,
    smoothing: str,
    mu: float,
    jm_lambda: float,
) -> Dict[str, float]:
    """score(D) = Σ_w P'(w) log P(w|D), in the order of doc_ids."""
    terms = [(t, w, model.collection_prob(t)) for t, w in expanded.items() if w > 0]
    scores: Dict[str, float] = {}
    for doc_id in doc_ids:
        counts, length = model.doc_stats(doc_id)
        score = 0.0
        for term, weight, p_collection in terms:
            p = smoothed_prob(counts.get(term, 0), length, p_collection, smoothing, mu, jm_lambda)
            score += weight * (math.log(p) if p > 0 else LOG_FLOOR)
        scores[doc_id] = score
    return scores


# ---------------------------------------------------------------------------
# Seed documents: which ones, how much each counts, and their word models
# ---------------------------------------------------------------------------
def seed_documents(model: CollectionModel, seed_doc_ids: Sequence[str]) -> List[str]:
    """Distinct seed documents that exist and are non-empty, in sorted order
    so the estimate does not depend on the order the seed arrives in."""
    return sorted({doc_id for doc_id in seed_doc_ids if model.doc_stats(doc_id)[1] > 0})


def query_coverage(counts: Mapping[str, int], query_terms: Sequence[str]) -> float:
    distinct = set(query_terms)
    return sum(1 for q in distinct if counts.get(q, 0) > 0) / len(distinct) if distinct else 1.0


def centrality(vectors: Mapping[str, Mapping[str, int]]) -> Dict[str, float]:
    """Mean cosine similarity of each document's term-count vector to the
    other documents' vectors (1.0 for a lone document)."""
    docs = list(vectors)
    norms = {d: math.sqrt(sum(c * c for c in vectors[d].values())) for d in docs}
    sims = {d: [] for d in docs}
    for i, a in enumerate(docs):
        for b in docs[i + 1 :]:
            small, large = (vectors[a], vectors[b]) if len(vectors[a]) <= len(vectors[b]) else (vectors[b], vectors[a])
            dot = sum(c * large.get(t, 0) for t, c in small.items())
            sim = dot / (norms[a] * norms[b]) if norms[a] and norms[b] else 0.0
            sims[a].append(sim)
            sims[b].append(sim)
    return {d: (sum(s) / len(s) if s else 1.0) for d, s in sims.items()}


def seed_weights(
    model: CollectionModel,
    query_terms: Sequence[str],
    seed_docs: Sequence[str],
    log_likelihoods: Mapping[str, float],
    params: FeedbackParams,
) -> Dict[str, float]:
    """P(D|Q) ∝ P(Q|D)^β, optionally times query coverage^γ and seed
    centrality^δ, normalised over the seed."""
    weights = document_weights({d: log_likelihoods[d] for d in seed_docs}, params.doc_weight_power)
    if params.coverage_power:
        weights = {d: w * query_coverage(model.doc_stats(d)[0], query_terms) ** params.coverage_power for d, w in weights.items()}
    if params.centrality_power and len(seed_docs) > 1:
        exclude = model.analyzer.stopwords
        vectors = {d: {t: c for t, c in model.doc_stats(d)[0].items() if t not in exclude} for d in seed_docs}
        central = centrality(vectors)
        weights = {d: w * central[d] ** params.centrality_power for d, w in weights.items()}
    return normalize(weights) or document_weights({d: log_likelihoods[d] for d in seed_docs})


def feedback_doc_model(model: CollectionModel, doc_id: str, doc_model: str, mu: float, exclude: frozenset) -> Dict[str, float]:
    """P(w|D) for the terms of one seed document: maximum likelihood
    c(w,D)/|D|, or Dirichlet-smoothed; terms in `exclude` are dropped."""
    counts, length = model.doc_stats(doc_id)
    if doc_model == "ml":
        return {t: c / length for t, c in counts.items() if t not in exclude}
    if doc_model == "dirichlet":
        return {
            t: (c + mu * model.collection_prob(t)) / (length + mu) for t, c in counts.items() if t not in exclude
        }
    raise ValueError(f"unknown feedback doc model {doc_model!r}; choose from {FEEDBACK_DOC_MODELS}")


def proximity_doc_model(sequence: Sequence[str], query_terms: Sequence[str], sigma: float, exclude: frozenset) -> Dict[str, float]:
    """Each occurrence of w at position j counts Σ_k exp(−(j − k)² / 2σ²)
    over the query-term positions k, normalised over the document. Empty if
    the document contains no query term."""
    wanted = set(query_terms)
    anchors = [k for k, term in enumerate(sequence) if term in wanted]
    if not anchors:
        return {}
    two_sigma_sq = 2.0 * sigma * sigma
    counts: Dict[str, float] = {}
    for j, term in enumerate(sequence):
        if term in exclude:
            continue
        mass = sum(math.exp(-((j - k) ** 2) / two_sigma_sq) for k in anchors)
        counts[term] = counts.get(term, 0.0) + mass
    return normalize(counts)


def seed_doc_models(
    model: CollectionModel, query_terms: Sequence[str], seed_docs: Sequence[str], params: FeedbackParams
) -> Dict[str, Dict[str, float]]:
    exclude = model.analyzer.stopwords if params.exclude_stopwords else frozenset()
    doc_models = {d: feedback_doc_model(model, d, params.doc_model, params.doc_mu, exclude) for d in seed_docs}
    if params.proximity_sigma > 0 and params.proximity_weight > 0:
        eta = params.proximity_weight
        for d in seed_docs:
            positional = proximity_doc_model(model.doc_sequence(d), query_terms, params.proximity_sigma, exclude)
            if positional:
                base = doc_models[d]
                doc_models[d] = {t: (1 - eta) * base.get(t, 0.0) + eta * positional.get(t, 0.0) for t in base}
    return doc_models


# ---------------------------------------------------------------------------
# Term-level refinements and the full estimate
# ---------------------------------------------------------------------------
def adjust_terms(
    relevance_model: Mapping[str, float],
    p_w_given_d: Mapping[str, Mapping[str, float]],
    weights: Mapping[str, float],
    model: CollectionModel,
    params: FeedbackParams,
) -> Dict[str, float]:
    """Apply the Com(w,F), IDF and min_df refinements to P(w|R)."""
    if not (params.com_power or params.idf_power or params.min_df > 1):
        return dict(relevance_model)
    support: Dict[str, float] = {}
    doc_freq: Counter = Counter()
    for d, terms in p_w_given_d.items():
        for t in terms:
            support[t] = support.get(t, 0.0) + weights.get(d, 0.0)
            doc_freq[t] += 1
    adjusted = {}
    for term, p in relevance_model.items():
        if doc_freq[term] < params.min_df:
            continue
        if params.com_power:
            p *= support[term] ** params.com_power
        if params.idf_power:
            p *= math.log(model.collection_length / model.term_counts[term]) ** params.idf_power
        adjusted[term] = p
    return normalize(adjusted)


def _single_relevance_model(model, query_terms, p_w_given_d, weights, params, p_q_given_d) -> Dict[str, float]:
    if params.model == "rm1":
        base = rm1(p_w_given_d, weights)
    elif params.model == "rm2":
        base = rm2(p_w_given_d, p_q_given_d, query_terms)
    else:
        raise ValueError(f"unknown feedback model {params.model!r}; choose from {FEEDBACK_MODELS}")
    return adjust_terms(base, p_w_given_d, weights, model, params)


def bootstrap_relevance_model(
    model: CollectionModel,
    query_terms: Sequence[str],
    p_w_given_d: Mapping[str, Mapping[str, float]],
    weights: Mapping[str, float],
    params: FeedbackParams,
) -> Dict[str, float]:
    """RM1 averaged over `params.bootstrap` resamples (with replacement) of
    the seed, minus bootstrap_risk × its per-term standard deviation. The
    resamples are seeded from the query and seed, so the result is
    deterministic."""
    docs = list(p_w_given_d)
    rng = random.Random(zlib.crc32(("|".join(query_terms) + "#" + "|".join(docs)).encode("utf-8")))
    models = []
    for _ in range(params.bootstrap):
        drawn = Counter(docs[rng.randrange(len(docs))] for _ in docs)
        sample_weights = normalize({d: weights[d] * n for d, n in drawn.items()})
        if not sample_weights:
            continue
        sample_docs = {d: p_w_given_d[d] for d in drawn}
        models.append(adjust_terms(rm1(sample_docs, sample_weights), sample_docs, sample_weights, model, params))
    if not models:
        return _single_relevance_model(model, query_terms, p_w_given_d, weights, params, None)
    vocabulary = list(dict.fromkeys(t for m in models for t in m))
    robust = {}
    for term in vocabulary:
        values = [m.get(term, 0.0) for m in models]
        mean = sum(values) / len(values)
        std = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
        robust[term] = max(0.0, mean - params.bootstrap_risk * std)
    return normalize(robust)


def expanded_query_model(
    model: CollectionModel,
    query_terms: Sequence[str],
    seed_docs: Sequence[str],
    log_likelihoods: Mapping[str, float],
    params: FeedbackParams,
    query_weights: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """P'(w): the (refined) RM1 or RM2 relevance model of `seed_docs`,
    interpolated with the query model (rm3). `log_likelihoods` holds
    log P(Q|D) for every seed document, computed exactly as
    score_candidates() scores documents."""
    weights = seed_weights(model, query_terms, seed_docs, log_likelihoods, params)
    p_w_given_d = seed_doc_models(model, query_terms, seed_docs, params)
    p_q_given_d = None
    if params.model == "rm2":
        p_q_given_d = {}
        for d in seed_docs:
            counts, length = model.doc_stats(d)
            p_q_given_d[d] = {
                q: smoothed_prob(counts.get(q, 0), length, model.collection_prob(q), params.smoothing, params.mu, params.jm_lambda)
                for q in query_terms
            }
    if params.bootstrap > 0 and params.model == "rm1":
        relevance_model = bootstrap_relevance_model(model, query_terms, p_w_given_d, weights, params)
    else:
        relevance_model = _single_relevance_model(model, query_terms, p_w_given_d, weights, params, p_q_given_d)
    return rm3(relevance_model, query_terms, params.lam, params.n_terms, query_weights)


def fuse_scores(primary: Mapping[str, float], secondary: Mapping[str, float], weight: float) -> Dict[str, float]:
    """(1 − weight)·z(primary) + weight·z(secondary), z-scoring each over the
    documents scored: fusing the expanded-query ranking with the original
    query's ranking to limit drift (Zighelnic & Kurland, SIGIR 2008)."""

    def zscores(scores: Mapping[str, float]) -> Dict[str, float]:
        values = list(scores.values())
        mean = sum(values) / len(values)
        std = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
        return {d: (s - mean) / std if std > 0 else 0.0 for d, s in scores.items()}

    if not primary:
        return {}
    zp, zs = zscores(primary), zscores(secondary)
    return {d: (1.0 - weight) * zp[d] + weight * zs[d] for d in primary}
