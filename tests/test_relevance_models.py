"""
tests/test_relevance_models.py -- hand-checkable examples for RM1, RM2, RM3
and the cross-entropy reranking in submission/relevance_models.py, plus
end-to-end behaviour of relevance_model_feedback().

Worked example used by the RM1 / RM2 tests (maximum-likelihood P(w|D)):
    D1 = "apple banana"                P(apple|D1) = 1/2, P(banana|D1) = 1/2
    D2 = "apple cherry cherry cherry"  P(apple|D2) = 1/4, P(cherry|D2) = 3/4
"""
import json
import math

import pytest

import submission.feedback as feedback
from submission.language_model import query_log_likelihood
from submission.relevance_models import (
    FeedbackParams,
    adjust_terms,
    centrality,
    cross_entropy_scores,
    document_weights,
    expanded_query_model,
    feedback_doc_model,
    fuse_scores,
    proximity_doc_model,
    rm1,
    rm2,
    rm3,
    seed_documents,
)

P_W_GIVEN_D = {"D1": {"apple": 1 / 2, "banana": 1 / 2}, "D2": {"apple": 1 / 4, "cherry": 3 / 4}}


def _assert_distribution(actual, expected):
    assert set(actual) == set(expected)
    for term, value in expected.items():
        assert actual[term] == pytest.approx(value), term


def test_rm1_matches_hand_computation():
    # P(w|R) = Σ_D P(w|D) P(D|Q) with P(D1|Q) = 3/4, P(D2|Q) = 1/4
    _assert_distribution(
        rm1(P_W_GIVEN_D, {"D1": 0.75, "D2": 0.25}),
        {"apple": 7 / 16, "banana": 6 / 16, "cherry": 3 / 16},  # 3/8+1/16, 3/8, 3/16
    )


def test_rm2_matches_hand_computation():
    # Query "apple cherry" with (smoothed) P(q|D):
    #   P(apple|D1) = 1/2, P(cherry|D1) = 1/10, P(apple|D2) = 1/4, P(cherry|D2) = 3/4
    # P(w) = (P(w|D1) + P(w|D2)) / 2:    apple 3/8, banana 1/4, cherry 3/8
    # P(D|w) = P(w|D) / Σ_D' P(w|D'):     apple D1 2/3, D2 1/3; banana D1 1; cherry D2 1
    # Σ_D P(apple|D) P(D|w):             apple 5/12, banana 1/2, cherry 1/4
    # Σ_D P(cherry|D) P(D|w):            apple 19/60, banana 1/10, cherry 3/4
    # P(w) x both sums, then normalise:  285 : 72 : 405  ->  95/254, 24/254, 135/254
    p_q_given_d = {"D1": {"apple": 1 / 2, "cherry": 1 / 10}, "D2": {"apple": 1 / 4, "cherry": 3 / 4}}
    _assert_distribution(
        rm2(P_W_GIVEN_D, p_q_given_d, ["apple", "cherry"]),
        {"apple": 95 / 254, "banana": 24 / 254, "cherry": 135 / 254},
    )
    # RM1 on the same evidence (P(D|Q) ∝ P(Q|D): 1/20 vs 3/16 -> 4/19, 15/19)
    # gives apple 23/76 < 95/254: RM2 favours words tied to *every* query term.
    _assert_distribution(
        rm1(P_W_GIVEN_D, {"D1": 4 / 19, "D2": 15 / 19}),
        {"apple": 23 / 76, "banana": 8 / 76, "cherry": 45 / 76},
    )


def test_rm2_equals_rm1_for_a_one_term_query():
    # With a single query term, P(w) cancels and RM2 reduces to RM1 with
    # P(D|Q) ∝ P(q|D): here 2/3 and 1/3 -> apple 5/12, banana 1/3, cherry 1/4.
    p_q_given_d = {"D1": {"apple": 1 / 2}, "D2": {"apple": 1 / 4}}
    expected = {"apple": 5 / 12, "banana": 1 / 3, "cherry": 1 / 4}
    _assert_distribution(rm2(P_W_GIVEN_D, p_q_given_d, ["apple"]), expected)
    _assert_distribution(rm1(P_W_GIVEN_D, {"D1": 2 / 3, "D2": 1 / 3}), expected)


def test_rm3_truncates_renormalises_and_interpolates():
    relevance_model = {"apple": 0.5, "banana": 0.3, "cherry": 0.2}
    # top-2 -> apple 0.625, banana 0.375; P(w|Q) = apple 0.5, date 0.5; λ = 0.4
    _assert_distribution(
        rm3(relevance_model, ["apple", "date"], lam=0.4, n_terms=2),
        {"apple": 0.4 * 0.5 + 0.6 * 0.625, "banana": 0.6 * 0.375, "date": 0.4 * 0.5},
    )
    assert {t: w for t, w in rm3(relevance_model, ["apple", "date"], 1.0, 2).items() if w > 0} == {
        "apple": 0.5,
        "date": 0.5,
    }


def test_document_weights_normalise_query_likelihoods_without_underflow():
    _assert_distribution(document_weights({"a": math.log(0.2), "b": math.log(0.6)}), {"a": 0.25, "b": 0.75})
    weights = document_weights({"a": -1000.0, "b": -1001.0})
    assert weights["a"] == pytest.approx(1 / (1 + math.exp(-1)))
    # power 2: P(D|Q) ∝ P(Q|D)^2 -> 0.04 : 0.36
    _assert_distribution(document_weights({"a": math.log(0.2), "b": math.log(0.6)}, power=2), {"a": 0.1, "b": 0.9})


class _FakeCollection:
    """Just enough of CollectionModel for adjust_terms: cf and |C|."""

    term_counts = {"apple": 30, "banana": 10, "cherry": 60}
    collection_length = 1000


def test_com_weighting_matches_hand_computation():
    # Com(w,F) = Σ_D P(D|Q)·[w ∈ D] with P(D1|Q) = 3/4, P(D2|Q) = 1/4:
    #   apple (both) 1, banana (D1) 3/4, cherry (D2) 1/4
    # RM1 7/16, 6/16, 3/16 times Com -> 7, 4.5, 0.75 (/16) -> normalise over 12.25
    weights = {"D1": 0.75, "D2": 0.25}
    adjusted = adjust_terms(rm1(P_W_GIVEN_D, weights), P_W_GIVEN_D, weights, _FakeCollection(), FeedbackParams(com_power=1.0))
    _assert_distribution(adjusted, {"apple": 7 / 12.25, "banana": 4.5 / 12.25, "cherry": 0.75 / 12.25})


def test_idf_weighting_and_min_df_match_hand_computation():
    weights = {"D1": 0.75, "D2": 0.25}
    relevance_model = rm1(P_W_GIVEN_D, weights)
    idf = {t: math.log(1000 / cf) for t, cf in _FakeCollection.term_counts.items()}
    raw = {t: relevance_model[t] * idf[t] for t in relevance_model}
    total = sum(raw.values())
    _assert_distribution(
        adjust_terms(relevance_model, P_W_GIVEN_D, weights, _FakeCollection(), FeedbackParams(idf_power=1.0)),
        {t: v / total for t, v in raw.items()},
    )
    # min_df = 2 keeps only terms found in both seed documents
    assert adjust_terms(relevance_model, P_W_GIVEN_D, weights, _FakeCollection(), FeedbackParams(min_df=2)) == {"apple": 1.0}


def test_proximity_doc_model_matches_hand_computation():
    # sigma = 1, one query-term occurrence at position 1:
    #   x (distance 1) e^-0.5, q (0) 1, y (1) e^-0.5, z (2) e^-2
    positional = proximity_doc_model(["x", "q", "y", "z"], ["q"], sigma=1.0, exclude=frozenset())
    raw = {"x": math.exp(-0.5), "q": 1.0, "y": math.exp(-0.5), "z": math.exp(-2)}
    total = sum(raw.values())
    _assert_distribution(positional, {t: v / total for t, v in raw.items()})
    assert proximity_doc_model(["x", "y"], ["q"], 1.0, frozenset()) == {}


def test_centrality_is_mean_cosine_similarity():
    # a·b = 1·1 = 1, |a| = |b| = √2 -> cos 1/2; c shares nothing -> 0
    vectors = {"a": {"x": 1, "y": 1}, "b": {"x": 1, "z": 1}, "c": {"w": 1}}
    central = centrality(vectors)
    assert central["a"] == pytest.approx((0.5 + 0.0) / 2)
    assert central["c"] == pytest.approx(0.0)


def test_fuse_scores_interpolates_z_scores():
    # z([1,2,3]) = [-1.2247, 0, 1.2247]; z([3,2,1]) is the reverse
    fused = fuse_scores({"a": 1.0, "b": 2.0, "c": 3.0}, {"a": 3.0, "b": 2.0, "c": 1.0}, weight=0.25)
    z = math.sqrt(3 / 2)
    assert fused["a"] == pytest.approx(0.75 * -z + 0.25 * z)
    assert fused["b"] == pytest.approx(0.0)
    assert fused["c"] == pytest.approx(0.75 * z - 0.25 * z)


# ---------------------------------------------------------------------------
# On a real (tiny) collection. Collection counts: apple 3, banana 2,
# cherry 3, date 1 (|C| = 9); Dirichlet mu = 2.
# ---------------------------------------------------------------------------
TINY_DOCS = [("d1", "apple banana apple"), ("d2", "banana cherry"), ("d3", "cherry cherry apple date")]
TINY_CONFIG = {
    "stemmer": "none",
    "split_alnum": False,
    "fold_accents": False,
    "doc_stopwords": False,
    "query_stopwords": True,
    "smoothing": "dirichlet",
    "background": "cf",
    "score_ranker": "ql",
    "lead_weight": 0.0,
    "prox_weight": 0.0,
    "first_pass_rrf": 0.0,
    "length_prior": 0.0,
    "mu": 2.0,
    "fb_model": "rm1",
    "fb_lambda": 0.5,
    "fb_terms": 0,
    "fb_doc_model": "ml",
    "fb_exclude_stopwords": True,
    "fb_min_df": 1,
}
ALL = ["d1", "d2", "d3"]


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    for key, value in TINY_CONFIG.items():
        monkeypatch.setitem(feedback.CONFIG, key, value)
    path = tmp_path / "corpus.jsonl"
    path.write_text("".join(json.dumps({"doc_id": d, "text": t}) + "\n" for d, t in TINY_DOCS), encoding="utf-8")
    feedback.prepare(str(path))
    return monkeypatch


def test_rm1_estimated_from_the_collection_matches_hand_computation(tiny):
    # Query "apple", seed {d1, d3}:
    #   P(apple|d1) = (2 + 2/3)/5 = 8/15, P(apple|d3) = (1 + 2/3)/6 = 5/18
    #   -> P(d1|Q) = 48/73, P(d3|Q) = 25/73
    #   ML: d1 apple 2/3, banana 1/3; d3 cherry 1/2, apple 1/4, date 1/4
    model = feedback._MODEL
    seed = seed_documents(model, ["d3", "d1"])
    log_likelihoods = {d: query_log_likelihood(["apple"], d, model, "dirichlet", 2.0, 0.5) for d in seed}
    params = FeedbackParams(model="rm1", lam=0.0, n_terms=0, doc_model="ml", mu=2.0, doc_mu=2.0)
    expanded = expanded_query_model(model, ["apple"], seed, log_likelihoods, params)
    _assert_distribution(
        {t: w for t, w in expanded.items() if w > 0},
        {"apple": 153 / 292, "banana": 64 / 292, "cherry": 50 / 292, "date": 25 / 292},
    )


def test_feedback_doc_models_match_hand_computation(tiny):
    # d1 = "apple banana apple", |d1| = 3; P(apple|C) = 3/9, P(banana|C) = 2/9
    model = feedback._MODEL
    _assert_distribution(feedback_doc_model(model, "d1", "ml", 2.0, frozenset()), {"apple": 2 / 3, "banana": 1 / 3})
    _assert_distribution(
        feedback_doc_model(model, "d1", "dirichlet", 2.0, frozenset()),
        {"apple": (2 + 2 * 3 / 9) / 5, "banana": (1 + 2 * 2 / 9) / 5},  # 8/15, 13/45
    )


def test_cross_entropy_matches_hand_computation(tiny):
    scores = cross_entropy_scores({"apple": 0.5, "cherry": 0.5}, ALL, feedback._MODEL, "dirichlet", 2.0, 0.5)
    assert scores["d1"] == pytest.approx(0.5 * math.log(8 / 15) + 0.5 * math.log(2 / 15))
    assert scores["d2"] == pytest.approx(0.5 * math.log(1 / 6) + 0.5 * math.log(5 / 12))
    assert scores["d3"] == pytest.approx(0.5 * math.log(5 / 18) + 0.5 * math.log(4 / 9))


def _ids(results):
    return [doc_id for doc_id, _score in results]


@pytest.mark.parametrize("ranker", ["ql", "spud"])
@pytest.mark.parametrize("switch_off", ["lambda_one", "fb_model_none", "empty_seed"])
def test_feedback_switched_off_returns_exactly_score_candidates(tiny, ranker, switch_off):
    # One document model for Tracks A/B/C: with feedback off, relevance_model_feedback()
    # returns score_candidates()'s ranking AND scores, proximity term included.
    tiny.setitem(feedback.CONFIG, "score_ranker", ranker)
    tiny.setitem(feedback.CONFIG, "spud_mu", 2.0)
    tiny.setitem(feedback.CONFIG, "prox_weight", 0.5)
    seed = ["d1", "d3"]
    if switch_off == "lambda_one":
        tiny.setitem(feedback.CONFIG, "fb_lambda", 1.0)
    elif switch_off == "fb_model_none":
        tiny.setitem(feedback.CONFIG, "fb_model", "none")
    else:
        seed = []
    for query in ("apple cherry", "apple apple cherry", "cherry date apple", "banana"):
        assert feedback.relevance_model_feedback(query, seed, ALL, 3) == feedback.score_candidates(query, ALL, 3)


@pytest.mark.parametrize("ranker", ["ql", "spud"])
def test_feedback_on_scores_with_the_same_document_model(tiny, ranker):
    # λ < 1 changes the scores, but only through the expanded query: the feedback
    # score is the base model's score of the RM3 query scaled to |Q|, plus proximity.
    tiny.setitem(feedback.CONFIG, "score_ranker", ranker)
    tiny.setitem(feedback.CONFIG, "spud_mu", 2.0)
    tiny.setitem(feedback.CONFIG, "prox_weight", 0.5)
    terms = ["apple", "cherry"]
    seed = feedback.seed_documents(feedback._MODEL, ["d1", "d3"])
    seed_scores = feedback._raw_ranker_scores(terms, None, seed, feedback._MODEL, ranker)
    expanded = feedback.expanded_query_model(feedback._MODEL, terms, seed, seed_scores, feedback._feedback_params())
    expected = feedback._model_scores({t: 2 * w for t, w in expanded.items()}, ALL, feedback._MODEL, ranker)
    feedback._add_proximity(expected, ALL, terms, feedback._MODEL)
    results = dict(feedback.relevance_model_feedback("apple cherry", ["d1", "d3"], ALL, 3))
    assert results == pytest.approx(expected)
    assert results != dict(feedback.score_candidates("apple cherry", ALL, 3))


def test_feedback_ranking_genuinely_depends_on_seed(tiny):
    from_d1 = _ids(feedback.relevance_model_feedback("apple cherry", ["d1"], ALL, 3))
    from_d2 = _ids(feedback.relevance_model_feedback("apple cherry", ["d2"], ALL, 3))
    assert from_d1 != from_d2


def test_seed_order_duplicates_and_unknown_ids_do_not_change_the_result(tiny):
    reference = feedback.relevance_model_feedback("apple", ["d1", "d3"], ALL, 3)
    assert feedback.relevance_model_feedback("apple", ["d3", "missing", "d1", "d1"], ALL, 3) == reference


def test_only_candidates_are_returned_even_when_the_seed_has_other_documents(tiny):
    results = feedback.relevance_model_feedback("apple", ["d1", "d2", "d3"], ["d1", "d3"], 10)
    assert sorted(_ids(results)) == ["d1", "d3"]


@pytest.mark.parametrize("seed", [[], ["missing"]])
def test_unusable_seed_falls_back_to_query_likelihood(tiny, seed):
    assert feedback.relevance_model_feedback("apple", seed, ALL, 3) == feedback.score_candidates("apple", ALL, 3)


@pytest.mark.parametrize("fusion", [0.0, 0.5])
def test_fb_model_none_ignores_the_seed(tiny, fusion):
    tiny.setitem(feedback.CONFIG, "fb_model", "none")
    tiny.setitem(feedback.CONFIG, "first_pass_rrf", fusion)
    assert feedback.relevance_model_feedback("apple", ["d2"], ALL, 3) == feedback.score_candidates("apple", ALL, 3)


def test_rm2_feedback_runs_end_to_end(tiny):
    tiny.setitem(feedback.CONFIG, "fb_model", "rm2")
    results = feedback.relevance_model_feedback("apple cherry", ["d1", "d3"], ALL, 3)
    assert sorted(_ids(results)) == ALL
    assert [s for _d, s in results] == sorted((s for _d, s in results), reverse=True)
