"""
submission/language_model.py -- unigram language-model machinery shared by
score_candidates() and relevance_model_feedback():

  CollectionModel        collection-wide term statistics P(w|C), built once
                         in prepare(), plus per-document term counts that are
                         computed lazily (only for documents actually scored)
                         and cached.
  smoothed_prob          P(w|D) under Dirichlet, Jelinek-Mercer or two-stage
                         smoothing (Section 3.1).
  query_log_likelihood   log P(Q|D) = sum over query terms of log P(q|D),
                         optionally with P(q|D) a mixture of the whole
                         document's model and its lead's (first terms, where
                         the title sits).
  rank_by_score          top-k with deterministic tie-breaking.
  min_pair_distance /    the MinDist term-proximity measure of Tao & Zhai
  proximity_score        (SIGIR 2007), an optional extra signal on top of the
                         unigram score.

The background model P(w|C) is either the textbook collection-frequency
estimate cf(w)/|C| ("cf") or the document-frequency estimate
df(w)/sum_v df(v) used in Hiemstra's language model (1998; "df").

Collection counts are accumulated per distinct raw token and then mapped
through the analyzer. That gives exactly the totals you would get by
analysing every token, while calling the stemmer once per word type.
"""
import math
from collections import Counter
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

from submission.text_analysis import Analyzer

SMOOTHING_METHODS = ("dirichlet", "jm", "two_stage")
BACKGROUNDS = ("cf", "df")

# Same convention as submission/lm_utils.py: a very negative log-probability
# instead of -inf, so scores stay finite and comparable.
LOG_FLOOR = -50.0


class CollectionModel:
    def __init__(self, analyzer: Analyzer, drop_doc_stopwords: bool):
        self.analyzer = analyzer
        self.drop_doc_stopwords = drop_doc_stopwords
        self.doc_texts: Dict[str, str] = {}
        self.term_counts: Counter = Counter()
        self.collection_length = 0
        self._doc_cache: Dict[str, Tuple[Counter, int]] = {}
        self._sequence_cache: Dict[str, List[str]] = {}
        self._lead_cache: Dict[Tuple[str, int], Tuple[Counter, int]] = {}
        self.doc_freq: Counter = Counter()  # number of documents containing each term
        self.doc_freq_total = 0  # sum of doc_freq over all terms
        self.doc_length_hist: Counter = Counter()
        self.document_count = 0
        self.spud_background_mass = 0.0
        self.background = "cf"  # which P(w|C) collection_prob() returns

    @classmethod
    def from_corpus(
        cls, corpus: Iterable[Tuple[str, str]], analyzer: Analyzer, drop_doc_stopwords: bool
    ) -> "CollectionModel":
        model = cls(analyzer, drop_doc_stopwords)
        raw_counts: Counter = Counter()
        analyze = analyzer.analyze_token
        for doc_id, text in corpus:
            model.doc_texts[doc_id] = text
            tokens = analyzer.tokens(text)
            doc_raw_counts = Counter(tokens)
            raw_counts.update(doc_raw_counts)
            present = set()
            doc_length = 0
            for raw, count in doc_raw_counts.items():
                for term, is_stop in analyze(raw):
                    if not (drop_doc_stopwords and is_stop):
                        present.add(term)
                        doc_length += count
            model.doc_freq.update(present)
            model.doc_length_hist[doc_length] += 1
            model.document_count += 1
        for raw, count in raw_counts.items():
            for term, is_stop in analyzer.analyze_token(raw):
                if not (drop_doc_stopwords and is_stop):
                    model.term_counts[term] += count
        model.collection_length = sum(model.term_counts.values())
        model.doc_freq_total = sum(model.doc_freq.values())
        model.spud_background_mass = estimate_spud_background_mass(
            model.doc_freq_total, model.document_count, model.doc_length_hist
        )
        return model

    def collection_prob(self, term: str) -> float:
        """P(w|C), the background model every smoothing method uses:
          cf  cf(w) / |C|             (textbook; docs/RELEVANCE_FEEDBACK_PRIMER.md)
          df  df(w) / sum_v df(v)     (Hiemstra 1998: a term's share of documents,
                                       so a term repeated many times inside a
                                       few documents gets less background mass)
        Selected by self.background."""
        if self.background == "df":
            return self.doc_freq.get(term, 0) / self.doc_freq_total if self.doc_freq_total else 0.0
        if self.background != "cf":
            raise ValueError(f"unknown background {self.background!r}; choose from {BACKGROUNDS}")
        if self.collection_length == 0:
            return 0.0
        return self.term_counts.get(term, 0) / self.collection_length

    def doc_stats(self, doc_id: str) -> Tuple[Counter, int]:
        """(term counts, length) of one document, computed on first use and
        cached. An unknown doc_id behaves as an empty document."""
        cached = self._doc_cache.get(doc_id)
        if cached is None:
            terms = self.doc_sequence(doc_id)
            cached = (Counter(terms), len(terms))
            self._doc_cache[doc_id] = cached
        return cached

    def doc_sequence(self, doc_id: str) -> List[str]:
        """The document's terms in order (positions are needed for proximity
        features), computed on first use and cached."""
        cached = self._sequence_cache.get(doc_id)
        if cached is None:
            cached = self.analyzer.terms(self.doc_texts.get(doc_id, ""), self.drop_doc_stopwords)
            self._sequence_cache[doc_id] = cached
        return cached

    def lead_stats(self, doc_id: str, n_terms: int) -> Tuple[Counter, int]:
        """(term counts, length) of the document's first n_terms terms. The
        ir_datasets text format puts the title first, so this is a stand-in
        title field. Cached per (document, n_terms)."""
        key = (doc_id, n_terms)
        cached = self._lead_cache.get(key)
        if cached is None:
            lead = self.doc_sequence(doc_id)[:n_terms]
            cached = (Counter(lead), len(lead))
            self._lead_cache[key] = cached
        return cached

    def query_terms(self, query: str, drop_stopwords: bool, skip: FrozenSet[str] = frozenset()) -> List[str]:
        """Analysed query terms that occur in the collection (a term with
        P(w|C) = 0 would shift every document's score by the same amount).
        Raw tokens in `skip` are dropped. Falls back to keeping stopwords and
        skipped words if dropping them leaves nothing."""
        terms = [t for t in self.analyzer.terms(query, drop_stopwords, skip) if self.term_counts.get(t, 0) > 0]
        if not terms and (drop_stopwords or skip):
            return self.query_terms(query, drop_stopwords=False)
        return terms


def smoothed_prob(tf: int, doc_len: int, p_collection: float, method: str, mu: float, jm_lambda: float) -> float:
    """P(w|D) (Section 3.1):
      dirichlet  (tf + mu P(w|C)) / (|D| + mu)
      jm         (1 - lambda) tf/|D| + lambda P(w|C)
      two_stage  (1 - lambda) * dirichlet + lambda P(w|C)   (Zhai & Lafferty, 2002)
    """
    if method == "dirichlet":
        return (tf + mu * p_collection) / (doc_len + mu)
    if method == "jm":
        ml = tf / doc_len if doc_len > 0 else 0.0
        return (1.0 - jm_lambda) * ml + jm_lambda * p_collection
    if method == "two_stage":
        return (1.0 - jm_lambda) * (tf + mu * p_collection) / (doc_len + mu) + jm_lambda * p_collection
    raise ValueError(f"unknown smoothing {method!r}; choose from {SMOOTHING_METHODS}")


def query_log_likelihood(
    query_terms: Sequence[str],
    doc_id: str,
    model: CollectionModel,
    method: str,
    mu: float,
    jm_lambda: float,
    term_weights: Optional[Sequence[float]] = None,
    dir_plus_delta: float = 0.0,
    lead_weight: float = 0.0,
    lead_terms: int = 0,
    lead_mu: float = 0.0,
) -> float:
    """log P(Q|D) = sum_{q in Q} log P(q|D), repeated query terms counted
    once per occurrence.

    term_weights (aligned with query_terms) turns this into a weighted
    query model, sum_q w_q log P(q|D). dir_plus_delta > 0 adds the Dir+
    lower bound of Lv & Zhai (CIKM 2011), log(1 + delta / (mu P(q|C))), for
    every query term the document contains; added to the full log P(q|D) it
    ranks exactly like their Dir+ formula.

    lead_weight > 0 (with lead_terms > 0) makes P(q|D) a mixture of field
    models (Ogilvie & Callan, SIGIR 2003):
    (1 - lead_weight) P(q|D) + lead_weight P(q|lead), where the lead is the
    first lead_terms terms of D, smoothed the same way with prior lead_mu."""
    counts, length = model.doc_stats(doc_id)
    lead = model.lead_stats(doc_id, lead_terms) if lead_weight > 0 and lead_terms > 0 else None
    score = 0.0
    for i, term in enumerate(query_terms):
        tf = counts.get(term, 0)
        p_collection = model.collection_prob(term)
        p = smoothed_prob(tf, length, p_collection, method, mu, jm_lambda)
        if lead is not None:
            p_lead = smoothed_prob(lead[0].get(term, 0), lead[1], p_collection, method, lead_mu, jm_lambda)
            p = (1.0 - lead_weight) * p + lead_weight * p_lead
        contribution = math.log(p) if p > 0 else LOG_FLOOR
        if dir_plus_delta > 0 and tf > 0:
            contribution += math.log(1.0 + dir_plus_delta / (mu * p_collection))
        score += contribution * (term_weights[i] if term_weights is not None else 1.0)
    return score


def _digamma(x: float) -> float:
    """Accurate positive-x digamma approximation using recurrence followed
    by an asymptotic expansion. SPUD's collection-mass estimate only calls
    this with positive arguments."""
    if x <= 0:
        raise ValueError("digamma is only defined here for positive x")
    result = 0.0
    while x < 8.0:
        result -= 1.0 / x
        x += 1.0
    inv = 1.0 / x
    inv2 = inv * inv
    return result + math.log(x) - 0.5 * inv - inv2 * (
        1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0))
    )


def estimate_spud_background_mass(
    total_distinct_terms: int,
    document_count: int,
    length_hist: Mapping[int, int],
    initial: float = 200.0,
    max_iterations: int = 20,
) -> float:
    """Estimate SPUD's background DCM mass m_c by the fixed-point update in
    Cummins, Paik & Lv (TOIS 2015), Eq. 19. A document-length histogram makes
    each iteration O(number of distinct lengths), with no extra corpus pass."""
    if total_distinct_terms <= 0 or document_count <= 0:
        return 1.0
    mass = max(initial, 1e-6)
    for _ in range(max_iterations):
        psi_mass = _digamma(mass)
        denominator = sum(
            count * (_digamma(length + mass) - psi_mass)
            for length, count in length_hist.items()
            if length > 0 and count > 0
        )
        if denominator <= 0 or not math.isfinite(denominator):
            break
        updated = total_distinct_terms / denominator
        if updated <= 0 or not math.isfinite(updated):
            break
        if abs(updated - mass) <= 1e-8 * max(1.0, mass):
            mass = updated
            break
        mass = updated
    return mass


def spud_log_likelihood(
    query_counts: Mapping[str, float],
    doc_id: str,
    model: CollectionModel,
    mu: float,
) -> float:
    """Rank-equivalent SPUD-dir query likelihood (Cummins, Paik & Lv,
    TOIS 2015, Eq. 17).

    SPUD uses the number of distinct terms as document scope and normalises
    term frequency by average within-document frequency, making the score
    invariant to verbatim document duplication. Its background model is
    df(t) / sum_j |unique_terms(D_j)|, statistics already built by prepare().
    """
    if mu <= 0:
        raise ValueError("SPUD mu must be positive")
    query_length = sum(query_counts.values())
    if query_length <= 0:
        return 0.0
    counts, length = model.doc_stats(doc_id)
    distinct = len(counts)
    if length <= 0 or distinct <= 0 or model.doc_freq_total <= 0:
        return LOG_FLOOR * query_length

    score = query_length * math.log(mu / (mu + distinct))
    background_mass = model.doc_freq_total
    for term, query_count in query_counts.items():
        tf = counts.get(term, 0)
        df = model.doc_freq.get(term, 0)
        if tf > 0 and df > 0 and query_count > 0:
            score += query_count * math.log1p(
                distinct * tf * background_mass / (mu * length * df)
            )
    return score


def idf_weights(query_terms: Sequence[str], model: CollectionModel, power: float) -> Optional[List[float]]:
    """Per-term weights log(|C| / cf(q))^power, rescaled to average 1 so the
    score keeps the same scale as unweighted query likelihood. None when
    power is 0 (plain, unweighted query likelihood)."""
    if power == 0 or not query_terms:
        return None
    raw = [math.log(model.collection_length / model.term_counts[t]) ** power for t in query_terms]
    mean = sum(raw) / len(raw)
    return [w / mean for w in raw] if mean > 0 else None


def min_pair_distance(sequence: Sequence[str], query_terms: Sequence[str]) -> Optional[int]:
    """MinDist (Tao & Zhai, SIGIR 2007): the smallest distance, in positions,
    between occurrences of two DIFFERENT query terms in the document. None
    when fewer than two distinct query terms occur. One left-to-right pass:
    for each occurrence, the nearest earlier occurrence of every other query
    term is the last one seen."""
    wanted = set(query_terms)
    last: Dict[str, int] = {}
    best: Optional[int] = None
    for i, term in enumerate(sequence):
        if term in wanted:
            for other, j in last.items():
                if other != term and (best is None or i - j < best):
                    best = i - j
            last[term] = i
    return best


def proximity_score(sequence: Sequence[str], query_terms: Sequence[str], alpha: float) -> float:
    """pi(Q, D) = log(alpha + exp(-delta)), delta = MinDist, or |D| when fewer
    than two distinct query terms occur (Tao & Zhai 2007, alpha = 0.3 there).
    Bounded in (log alpha, log(alpha + e^-1)]: with alpha = 0.3 it moves a
    score by at most log(0.668 / 0.3) = 0.80, so it reorders documents whose
    query-likelihood scores are close rather than overriding the unigram model."""
    delta = min_pair_distance(sequence, query_terms)
    if delta is None:
        delta = len(sequence)
    return math.log(alpha + math.exp(-delta))


def rank_by_score(scores: Dict[str, float], k: int) -> List[Tuple[str, float]]:
    """Top-k (doc_id, score) pairs, best first. Ties keep the insertion
    order of `scores` (callers insert in candidate order), so the output
    never depends on hash ordering."""
    ranked = sorted(scores, key=lambda doc_id: -scores[doc_id])
    return [(doc_id, scores[doc_id]) for doc_id in ranked[: max(k, 0)]]
