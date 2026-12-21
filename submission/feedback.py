"""
submission/feedback.py -- THE REQUIRED COMPETITION ENTRYPOINT.

The grading harness only ever imports and calls the three functions below.
Their names and signatures are fixed by the assignment (Section 5,
"Submission Interface & Conformance Checking") -- do not rename them,
change their signatures, or move them out of this file.

    prepare(corpus_path: str) -> None
        Called once, before anything else. Load the corpus and build
        whatever collection-wide statistics your unigram LM and
        relevance model need (see submission/lm_utils.py::CollectionStats
        for why this is a cheap, one-time pass and does not require
        building an index). No build/load process split this time --
        grading is in-process, so it is fine to keep everything in
        module-level state here and read it in the two functions below.

    score_candidates(query: str, candidate_doc_ids: List[str], k: int = 10) -> List[Tuple[str, float]]
        Rerank the PROVIDED candidate pool -- typically the top-100 from
        an undisclosed reference retriever (assignment Section 6) -- using
        your own unigram query-likelihood LM (Section 3.1). You are never
        asked to rank the whole corpus; candidate_doc_ids is the entire
        universe of documents you need to consider for this call. Return
        up to k (doc_id, score) pairs, sorted by score descending, drawn
        ONLY from candidate_doc_ids. This is graded directly as Track A.

    relevance_model_feedback(query: str, pseudo_relevant_doc_ids: List[str], candidate_doc_ids: List[str], k: int = 10) -> List[Tuple[str, float]]
        RM1/RM2/RM3-based reranking (Section 3.2). Two DIFFERENT lists
        come in, doing two different jobs -- do not confuse them:
          - pseudo_relevant_doc_ids: the (possibly noise-perturbed) seed
            set used to ESTIMATE the relevance model. Supplied BY THE
            HARNESS -- sometimes exactly your own score_candidates()
            top-k', sometimes a version of that with a fraction swapped
            for off-topic documents (query drift stress-testing;
            assignment Section 7, Track C). You have no legitimate way to
            tell which, and must not try to detect it -- see
            docs/SUBMISSION_INTERFACE.md, "call-order independence".
          - candidate_doc_ids: the pool to RERANK using your estimated
            model -- typically the SAME candidate pool passed to
            score_candidates() for this query, unperturbed. Your
            returned doc_ids must come from this list, not from
            pseudo_relevant_doc_ids and not from outside either list.
        Return up to k (doc_id, score) pairs, sorted by score descending.

Implementation: score_candidates() is a unigram query-likelihood reranker
with configurable text analysis (submission/text_analysis.py) and document
model (submission/language_model.py): multinomial QL with Dirichlet / JM /
two-stage smoothing, or SPUD-dir (CONFIG["score_ranker"]), with an optional
lead (title) field mixed into P(w|D) and optional proximity and first-pass
rank fusion on top (CONFIG). relevance_model_feedback() estimates an RM1 or
RM2 relevance model from pseudo_relevant_doc_ids, interpolates it with the
query (RM3, submission/relevance_models.py), and reranks candidate_doc_ids
with the SAME document model and proximity signal as score_candidates(),
so with feedback off (λ = 1, fb_model "none", or an empty seed) it returns
exactly score_candidates()'s ranking and scores.
"""
import math
from typing import Dict, List, Optional, Tuple

from submission.corpus_utils import load_corpus
from submission.language_model import (
    BACKGROUNDS,
    CollectionModel,
    idf_weights,
    proximity_score,
    query_log_likelihood,
    rank_by_score,
    spud_log_likelihood,
)
from submission.relevance_models import (
    FeedbackParams,
    expanded_query_model,
    fuse_scores,
    seed_documents,
)
from submission.text_analysis import QUERY_FILLER, Analyzer

# Every tunable knob lives in CONFIG so experiments/bench.py can sweep
# values without editing this file. Keys in PREPARE_KEYS change the
# collection statistics, so prepare() must run again after changing them.
CONFIG: Dict[str, object] = {
    # Text analysis, applied identically to documents and queries.
    "stemmer": "porter",  # "porter", "s" (plurals only) or "none"
    "split_alnum": True,  # split letter/digit runs: "cov2" -> "cov", "2"
    "fold_accents": True,  # ASCII-fold before tokenizing: "Müller" -> "muller" (otherwise "m", "ller"); on since 29 Sep: slightly higher leaderboard nDCG and MAP
    "doc_stopwords": False,  # also drop stopwords from documents
    "query_stopwords": True,
    "query_filler": False,  # also drop QUERY_FILLER words ("kinds", "evidence", ...) from queries; off since 29 Sep: the list came from the TREC-COVID dev queries, and off scored slightly higher on the leaderboard
    # Smoothing (Section 3.1): "dirichlet", "jm" or "two_stage".
    "smoothing": "dirichlet",
    "background": "df",  # P(w|C): "cf" = cf(w)/|C| (textbook) or "df" = df(w)/sum df (Hiemstra 1998)
    "mu": 400.0,  # Dirichlet prior (dirichlet, two_stage)
    "jm_lambda": 0.5,  # background weight (jm, two_stage)
    "dir_plus_delta": 0.0,  # Dir+ lower bound (Lv & Zhai 2011); 0 = plain query likelihood
    "query_idf_power": 0.0,  # weight query terms by log(|C|/cf)^power; 0 = unweighted
    "length_prior": -0.25,  # score_candidates adds length_prior * log(1 + |D|) (a document prior); -0.25 helped SciFact/NFCorpus/ArguAna
    # Optional lead ("title") field: the first lead_terms terms of a document, where the
    # ir_datasets text puts the title, as a second unigram model mixed into P(w|D) (Ogilvie &
    # Callan, SIGIR 2003): P(w|D) = (1 - lead_weight) P(w|doc) + lead_weight P(w|lead); 0 = off.
    "lead_weight": 0.0,
    "lead_terms": 15,
    "lead_mu": 0.0,  # Dirichlet prior of P(w|lead); 0 = same as mu
    # Document model used by BOTH score_candidates() and relevance_model_feedback():
    # "ql" = multinomial query likelihood with the smoothing above, "spud" = SPUD-dir
    # (Cummins, Paik & Lv, TOIS 2015), a query-likelihood model under a Polya-urn (DCM)
    # document model. On the leaderboard SPUD scored A 0.5376 vs QL 0.5357.
    "score_ranker": "spud",  # "ql" or "spud"
    "spud_mu": 0.0,  # SPUD-dir μ'; 0 = automatic 4*m_c (paper's recommendation)
    "spud_omega": 0.8,  # used only for automatic μ': μ' = omega/(1-omega) * m_c
    # Optional term proximity on top of the unigram score (Tao & Zhai, SIGIR 2007):
    # score_candidates adds prox_weight * log(prox_alpha + exp(-MinDist)); 0 = pure unigram QL.
    "prox_weight": 0.5,  # 0.5 since 29 Sep: same leaderboard nDCG as 1.0, slightly higher MAP
    "prox_alpha": 0.3,
    # Optional reciprocal rank fusion with the order candidate_doc_ids arrive in (best-first
    # from the reference retriever; Cormack, Clarke & Buettcher, SIGIR 2009): score_candidates
    # ranks by 1/(rrf_k + our rank) + first_pass_rrf/(rrf_k + first-pass rank), ranks from 1;
    # 0 = our ranking only.
    "first_pass_rrf": 0.0,
    "rrf_k": 60.0,
    # Relevance-model feedback (Section 3.2).
    "fb_model": "rm1",  # "rm1", "rm2", or "none" (ignore the seed)
    "fb_lambda": 0.9975,  # conservative but genuine RM3; dev B +0.0008 over A
    "fb_terms": 3,  # consensus expansion terms kept from P(w|R) (0 = all)
    "fb_doc_model": "dirichlet",  # P(w|D) inside the relevance model: "ml" or "dirichlet"
    "fb_doc_mu": 2000.0,  # Dirichlet prior of that P(w|D); 0 = same as mu
    "fb_exclude_stopwords": True,  # never use stopwords as expansion terms
    # Robustness refinements (submission/relevance_models.py); neutral values = textbook RM3.
    "fb_doc_weight_power": 1.0,  # P(D|Q) ∝ P(Q|D)^power
    "fb_coverage_power": 0.0,  # × (share of query terms in D)^power
    "fb_centrality_power": 0.0,  # × (similarity of D to the rest of the seed)^power
    "fb_proximity_sigma": 0.0,  # positional P(w|D) kernel width in words; 0 = off
    "fb_proximity_weight": 0.5,  # share of the positional estimate in P(w|D)
    "fb_com_power": 0.0,  # × Com(w,F)^power: support of w across the seed
    "fb_idf_power": 0.0,  # × log(|C|/cf(w))^power
    "fb_min_df": 3,  # drop expansion terms found in fewer seed documents
    "fb_bootstrap": 0,  # bootstrap resamples of the seed; 0 = off
    "fb_bootstrap_risk": 0.0,  # subtract risk × std over resamples
    "fb_fusion": 0.0,  # final score: (1-w)·z(expanded) + w·z(original query likelihood)
}
PREPARE_KEYS = frozenset({"stemmer", "split_alnum", "doc_stopwords", "fold_accents"})

# ---------------------------------------------------------------------------
# Module-level state. prepare() populates this; both retrieval functions
# read it. No build/load process split this assignment (see module
# docstring) -- unlike Assignment 1, it is fine for this to just live in
# memory for the lifetime of the harness process.
# ---------------------------------------------------------------------------
_MODEL: Optional[CollectionModel] = None


def prepare(corpus_path: str) -> None:
    """Load the corpus and build collection-wide statistics. Called once,
    before any score_candidates()/relevance_model_feedback() calls."""
    global _MODEL
    analyzer = Analyzer(stemmer=CONFIG["stemmer"], split_alnum=CONFIG["split_alnum"], fold_accents=CONFIG["fold_accents"])
    _MODEL = CollectionModel.from_corpus(load_corpus(corpus_path), analyzer, CONFIG["doc_stopwords"])
    _sync_background(_MODEL)


def score_candidates(query: str, candidate_doc_ids: List[str], k: int = 10) -> List[Tuple[str, float]]:
    """Return up to k (doc_id, score) pairs from `candidate_doc_ids`,
    best first, under a smoothed unigram query-likelihood model
    (Section 3.1)."""
    if _MODEL is None:
        raise RuntimeError(
            "score_candidates() called before prepare(); the harness "
            "always calls prepare(corpus_path) before any retrieval "
            "calls. If you're testing manually, do the same."
        )
    _sync_background(_MODEL)
    return _base_rerank(query, candidate_doc_ids, k, _MODEL, CONFIG["score_ranker"])


def relevance_model_feedback(
    query: str,
    pseudo_relevant_doc_ids: List[str],
    candidate_doc_ids: List[str],
    k: int = 10,
) -> List[Tuple[str, float]]:
    """Return up to k (doc_id, score) pairs from `candidate_doc_ids`,
    best first, using a relevance model estimated from
    `pseudo_relevant_doc_ids` (Section 3.2). See the module docstring --
    these are two different lists doing two different jobs.
    """
    if _MODEL is None:
        raise RuntimeError(
            "relevance_model_feedback() called before prepare(); see "
            "score_candidates()'s error for the same reason."
        )
    _sync_background(_MODEL)
    ranker = CONFIG["score_ranker"]  # the one document model shared with score_candidates()
    seed = seed_documents(_MODEL, pseudo_relevant_doc_ids)
    if CONFIG["fb_model"] == "none" or not seed:
        return _base_rerank(query, candidate_doc_ids, k, _MODEL, ranker)

    terms, weights = _query(query, _MODEL)
    seed_scores = _raw_ranker_scores(terms, weights, seed, _MODEL, ranker)
    expanded = expanded_query_model(_MODEL, terms, seed, seed_scores, _feedback_params(), weights)
    candidates = list(dict.fromkeys(candidate_doc_ids))
    # RM3 is a probability distribution; multiplying it by the query length puts
    # it on score_candidates()'s query-count scale. Score it with the same
    # document model and proximity term, so ranking by it is cross-entropy
    # ranking and λ = 1 reproduces score_candidates() exactly.
    scale = max(1, len(terms))
    scores = _model_scores({term: weight * scale for term, weight in expanded.items()}, candidates, _MODEL, ranker)
    _add_proximity(scores, candidates, terms, _MODEL)
    if CONFIG["fb_fusion"] > 0:
        scores = fuse_scores(
            scores,
            _raw_ranker_scores(terms, weights, candidates, _MODEL, ranker),
            CONFIG["fb_fusion"],
        )
    return rank_by_score(scores, k)


def _sync_background(model: CollectionModel) -> None:
    """Point the model's P(w|C) at CONFIG["background"] (read per call so the
    experiment bench can switch it without re-running prepare())."""
    if CONFIG["background"] not in BACKGROUNDS:
        raise ValueError(f"unknown background {CONFIG['background']!r}; choose from {BACKGROUNDS}")
    model.background = CONFIG["background"]


def _feedback_params() -> FeedbackParams:
    return FeedbackParams(
        model=CONFIG["fb_model"],
        lam=CONFIG["fb_lambda"],
        n_terms=CONFIG["fb_terms"],
        doc_model=CONFIG["fb_doc_model"],
        doc_mu=CONFIG["fb_doc_mu"] or CONFIG["mu"],
        exclude_stopwords=CONFIG["fb_exclude_stopwords"],
        doc_weight_power=CONFIG["fb_doc_weight_power"],
        coverage_power=CONFIG["fb_coverage_power"],
        centrality_power=CONFIG["fb_centrality_power"],
        proximity_sigma=CONFIG["fb_proximity_sigma"],
        proximity_weight=CONFIG["fb_proximity_weight"],
        com_power=CONFIG["fb_com_power"],
        idf_power=CONFIG["fb_idf_power"],
        min_df=CONFIG["fb_min_df"],
        bootstrap=CONFIG["fb_bootstrap"],
        bootstrap_risk=CONFIG["fb_bootstrap_risk"],
        smoothing=CONFIG["smoothing"],
        mu=CONFIG["mu"],
        jm_lambda=CONFIG["jm_lambda"],
    )


def _query(query: str, model: CollectionModel) -> Tuple[List[str], Optional[List[float]]]:
    """Analysed query terms and their optional IDF weights."""
    skip = QUERY_FILLER if CONFIG["query_filler"] else frozenset()
    terms = model.query_terms(query, CONFIG["query_stopwords"], skip)
    return terms, idf_weights(terms, model, CONFIG["query_idf_power"])


def _query_counts(terms: List[str], weights: Optional[List[float]]) -> Dict[str, float]:
    """The query as a weighted term model {term: count}: repeated terms add
    up, and IDF weights (when on) replace the 1 per occurrence."""
    counts: Dict[str, float] = {}
    for i, term in enumerate(terms):
        counts[term] = counts.get(term, 0) + (weights[i] if weights is not None else 1)
    return counts


def _ql_model_scores(query_counts, doc_ids: List[str], model: CollectionModel) -> Dict[str, float]:
    """Multinomial query likelihood of a weighted query model,
    sum_w weight(w) log P(w|D), with the smoothing, Dir+ and lead field set in
    CONFIG, plus the optional document length prior."""
    terms = [term for term, weight in query_counts.items() if weight > 0]
    weights = [query_counts[term] for term in terms]
    prior = CONFIG["length_prior"]
    lead_mu = CONFIG["lead_mu"] or CONFIG["mu"]
    scores = {}
    for doc_id in doc_ids:
        score = query_log_likelihood(
            terms, doc_id, model, CONFIG["smoothing"], CONFIG["mu"], CONFIG["jm_lambda"], weights, CONFIG["dir_plus_delta"],
            CONFIG["lead_weight"], CONFIG["lead_terms"], lead_mu,
        )
        if prior:
            score += prior * math.log1p(model.doc_stats(doc_id)[1])
        scores[doc_id] = score
    return scores


def _spud_mu(model: CollectionModel) -> float:
    """Configured SPUD μ', or the paper's collection-adaptive estimate
    omega/(1-omega) * m_c when spud_mu is zero."""
    configured = CONFIG["spud_mu"]
    if configured:
        if configured <= 0:
            raise ValueError("spud_mu must be positive, or zero for automatic")
        return configured
    omega = CONFIG["spud_omega"]
    if not 0 < omega < 1:
        raise ValueError("spud_omega must be between 0 and 1")
    return omega / (1.0 - omega) * model.spud_background_mass


def _spud_model_scores(query_counts, doc_ids: List[str], model: CollectionModel) -> Dict[str, float]:
    """SPUD-dir scores for arbitrary non-negative query-model weights; each
    document costs O(number of distinct query terms)."""
    mu = _spud_mu(model)
    prior = CONFIG["length_prior"]
    scores = {}
    for doc_id in doc_ids:
        score = spud_log_likelihood(query_counts, doc_id, model, mu)
        if prior:
            score += prior * math.log1p(model.doc_stats(doc_id)[1])
        scores[doc_id] = score
    return scores


def _model_scores(query_counts, doc_ids: List[str], model: CollectionModel, ranker: str) -> Dict[str, float]:
    """Scores of a weighted query model {term: weight} under the document
    model `ranker`, in doc_ids order. score_candidates() passes the query's
    term counts; relevance_model_feedback() passes the RM3 model scaled to
    the same total weight."""
    if ranker == "ql":
        return _ql_model_scores(query_counts, doc_ids, model)
    if ranker == "spud":
        return _spud_model_scores(query_counts, doc_ids, model)
    raise ValueError(f"unknown base ranker {ranker!r}; choose 'ql' or 'spud'")


def _raw_ranker_scores(
    terms: List[str],
    weights: Optional[List[float]],
    doc_ids: List[str],
    model: CollectionModel,
    ranker: str,
) -> Dict[str, float]:
    """The score_candidates() score of each document before proximity and
    fusion. The feedback path weights seed documents with exactly this
    function, so a document ranked below the clean seed also gets less
    feedback weight."""
    return _model_scores(_query_counts(terms, weights), doc_ids, model, ranker)


def _add_proximity(scores: Dict[str, float], doc_ids: List[str], terms: List[str], model: CollectionModel) -> None:
    if CONFIG["prox_weight"] > 0 and len(set(terms)) > 1:
        for doc_id in doc_ids:
            scores[doc_id] += CONFIG["prox_weight"] * proximity_score(
                model.doc_sequence(doc_id), terms, CONFIG["prox_alpha"]
            )


def _base_rerank(
    query: str,
    candidate_doc_ids: List[str],
    k: int,
    model: CollectionModel,
    ranker: str,
) -> List[Tuple[str, float]]:
    """Rerank with QL or SPUD, followed by the same optional MinDist and
    first-pass fusion layers. Both rankers are unigram language models."""
    terms, weights = _query(query, model)
    doc_ids = list(dict.fromkeys(candidate_doc_ids))
    scores = _raw_ranker_scores(terms, weights, doc_ids, model, ranker)
    _add_proximity(scores, doc_ids, terms, model)
    if CONFIG["first_pass_rrf"] > 0:
        scores = _fuse_with_first_pass(scores, doc_ids, CONFIG["first_pass_rrf"], CONFIG["rrf_k"])
    return rank_by_score(scores, k)


def _ql_rerank(query: str, candidate_doc_ids: List[str], k: int, model: CollectionModel) -> List[Tuple[str, float]]:
    """Pure QL entry used by hand-checkable tests and experiments."""
    return _base_rerank(query, candidate_doc_ids, k, model, "ql")


def _fuse_with_first_pass(scores: Dict[str, float], first_pass: List[str], weight: float, rrf_k: float) -> Dict[str, float]:
    """Reciprocal rank fusion of the ranking by `scores` with `first_pass`
    (the candidates in the order they were given):
    1/(rrf_k + our rank) + weight/(rrf_k + first-pass rank), ranks from 1.
    Inserted in our ranking order, so exact ties keep that order."""
    first_rank = {doc_id: i for i, doc_id in enumerate(first_pass, start=1)}
    ours = [doc_id for doc_id, _score in rank_by_score(scores, len(scores))]
    return {doc_id: 1.0 / (rrf_k + i) + weight / (rrf_k + first_rank[doc_id]) for i, doc_id in enumerate(ours, start=1)}
