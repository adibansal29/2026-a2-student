"""
tests/test_language_model.py -- hand-checkable examples for the unigram
query-likelihood reranker (Track A) and the text analysis feeding it.

The tiny corpus below has collection counts apple 3, banana 2, cherry 3,
date 1 (|C| = 9), so P(apple|C) = P(cherry|C) = 1/3, and every expected
score is written as the exact fraction you get on paper from the smoothing
formulas in docs/RELEVANCE_FEEDBACK_PRIMER.md.
"""
import json
import math
import os
from collections import Counter

import pytest

import submission.feedback as feedback
from submission.corpus_utils import load_corpus
from submission.language_model import CollectionModel, min_pair_distance, proximity_score, spud_log_likelihood
from submission.text_analysis import QUERY_FILLER, Analyzer, ascii_fold, porter_stem, s_stem

TINY_DOCS = [
    ("d1", "apple banana apple"),  # |D| = 3
    ("d2", "banana cherry"),  # |D| = 2
    ("d3", "cherry cherry apple date"),  # |D| = 4
]
# Textbook settings: P(w|C) = cf/|C|, no lead field, no proximity term and
# no first-pass fusion, so every expected score below is plain unigram
# query likelihood.
PLAIN_ANALYSIS = {
    "stemmer": "none",
    "split_alnum": False,
    "fold_accents": False,
    "doc_stopwords": False,
    "query_stopwords": True,
    "background": "cf",
    "score_ranker": "ql",
    "fb_fallback_ranker": "same",
    "lead_weight": 0.0,
    "prox_weight": 0.0,
    "first_pass_rrf": 0.0,
}
TOY_CORPUS = os.path.join(os.path.dirname(__file__), "..", "data", "toy", "corpus.jsonl")


def _write_corpus(path, docs):
    path.write_text("".join(json.dumps({"doc_id": d, "text": t}) + "\n" for d, t in docs), encoding="utf-8")
    return str(path)


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    for key, value in PLAIN_ANALYSIS.items():
        monkeypatch.setitem(feedback.CONFIG, key, value)
    feedback.prepare(_write_corpus(tmp_path / "corpus.jsonl", TINY_DOCS))
    return monkeypatch


def _scores(query, doc_ids=("d1", "d2", "d3")):
    return dict(feedback.score_candidates(query, list(doc_ids), len(doc_ids)))


def test_dirichlet_matches_hand_computation(tiny):
    # P(w|D) = (c(w,D) + mu P(w|C)) / (|D| + mu), mu = 2
    tiny.setitem(feedback.CONFIG, "smoothing", "dirichlet")
    tiny.setitem(feedback.CONFIG, "mu", 2.0)
    scores = _scores("apple cherry")
    assert scores["d1"] == pytest.approx(math.log(8 / 15) + math.log(2 / 15))  # (2+2/3)/5, (0+2/3)/5
    assert scores["d2"] == pytest.approx(math.log(1 / 6) + math.log(5 / 12))  # (0+2/3)/4, (1+2/3)/4
    assert scores["d3"] == pytest.approx(math.log(5 / 18) + math.log(4 / 9))  # (1+2/3)/6, (2+2/3)/6
    assert [d for d, _ in feedback.score_candidates("apple cherry", ["d1", "d2", "d3"], 3)] == ["d3", "d1", "d2"]


def test_document_frequency_background_matches_hand_computation(tiny):
    # df: apple 2, banana 2, cherry 2, date 1 -> sum df = 7, P(apple|C) = P(cherry|C) = 2/7
    tiny.setitem(feedback.CONFIG, "background", "df")
    tiny.setitem(feedback.CONFIG, "smoothing", "dirichlet")
    tiny.setitem(feedback.CONFIG, "mu", 2.0)
    scores = _scores("apple cherry")
    assert scores["d1"] == pytest.approx(math.log(18 / 35) + math.log(4 / 35))  # (2+4/7)/5, (0+4/7)/5
    assert scores["d2"] == pytest.approx(math.log(1 / 7) + math.log(11 / 28))  # (0+4/7)/4, (1+4/7)/4
    assert scores["d3"] == pytest.approx(math.log(11 / 42) + math.log(3 / 7))  # (1+4/7)/6, (2+4/7)/6


def test_spud_matches_hand_computation(tiny):
    # SPUD background mass A = sum_D |unique(D)| = 2 + 2 + 3 = 7;
    # df(apple) = df(cherry) = 2. With mu'=2:
    # score = |Q| log(mu'/(mu'+V_D))
    #       + sum_matched log(1 + V_D*tf*A/(mu'*|D|*df)).
    tiny.setitem(feedback.CONFIG, "score_ranker", "spud")
    tiny.setitem(feedback.CONFIG, "spud_mu", 2.0)
    scores = _scores("apple cherry")
    assert scores["d1"] == pytest.approx(2 * math.log(1 / 2) + math.log(10 / 3))
    assert scores["d2"] == pytest.approx(2 * math.log(1 / 2) + math.log(11 / 4))
    assert scores["d3"] == pytest.approx(2 * math.log(2 / 5) + math.log(37 / 16) + math.log(29 / 8))
    assert [d for d, _ in feedback.score_candidates("apple cherry", ["d1", "d2", "d3"], 3)] == ["d3", "d1", "d2"]
    assert feedback._MODEL.spud_background_mass > 0
    tiny.setitem(feedback.CONFIG, "spud_mu", 0.0)
    tiny.setitem(feedback.CONFIG, "spud_omega", 0.8)
    assert feedback._spud_mu(feedback._MODEL) == pytest.approx(4 * feedback._MODEL.spud_background_mass)


def test_spud_is_invariant_to_verbatim_document_duplication(tmp_path):
    docs = [("short", "apple banana"), ("verbose", "apple banana apple banana")]
    model = CollectionModel.from_corpus(
        load_corpus(_write_corpus(tmp_path / "spud.jsonl", docs)),
        Analyzer(stemmer="none", split_alnum=False),
        False,
    )
    query = {"apple": 1.0}
    assert spud_log_likelihood(query, "short", model, 2.0) == pytest.approx(
        spud_log_likelihood(query, "verbose", model, 2.0)
    )


def test_lead_field_mixture_matches_hand_computation(tiny):
    # Lead = each document's first term (d1 apple, d2 banana, d3 cherry), smoothed like
    # the document with mu = 2; P(q|D) = 0.5 P(q|doc) + 0.5 P(q|lead).
    tiny.setitem(feedback.CONFIG, "smoothing", "dirichlet")
    tiny.setitem(feedback.CONFIG, "mu", 2.0)
    tiny.setitem(feedback.CONFIG, "lead_weight", 0.5)
    tiny.setitem(feedback.CONFIG, "lead_terms", 1)
    tiny.setitem(feedback.CONFIG, "lead_mu", 2.0)
    scores = _scores("apple cherry")
    assert scores["d1"] == pytest.approx(math.log(49 / 90) + math.log(8 / 45))  # (8/15 + 5/9)/2, (2/15 + 2/9)/2
    assert scores["d2"] == pytest.approx(math.log(7 / 36) + math.log(23 / 72))  # (1/6 + 2/9)/2, (5/12 + 2/9)/2
    assert scores["d3"] == pytest.approx(math.log(1 / 4) + math.log(1 / 2))  # (5/18 + 2/9)/2, (4/9 + 5/9)/2


def test_min_pair_distance_and_proximity_score():
    assert min_pair_distance(["a", "x", "b", "a"], ["a", "b"]) == 1  # b at 2, a at 3
    assert min_pair_distance(["a", "x", "x", "b"], ["a", "b"]) == 3
    assert min_pair_distance(["a", "a", "x"], ["a", "b"]) is None  # only one distinct query term
    assert min_pair_distance(["a", "b"], ["a"]) is None
    assert proximity_score(["a", "b"], ["a", "b"], 0.3) == pytest.approx(math.log(0.3 + math.exp(-1)))
    assert proximity_score(["a", "x", "x"], ["a", "b"], 0.3) == pytest.approx(math.log(0.3 + math.exp(-3)))  # delta = |D|


def test_proximity_term_is_added_to_query_likelihood(tiny):
    tiny.setitem(feedback.CONFIG, "smoothing", "dirichlet")
    tiny.setitem(feedback.CONFIG, "mu", 2.0)
    tiny.setitem(feedback.CONFIG, "prox_weight", 1.0)
    tiny.setitem(feedback.CONFIG, "prox_alpha", 0.3)
    scores = _scores("apple cherry")
    # MinDist: d1 has no cherry -> |D| = 3; d2 has no apple -> |D| = 2; d3 cherry@1, apple@2 -> 1
    assert scores["d1"] == pytest.approx(math.log(8 / 15) + math.log(2 / 15) + math.log(0.3 + math.exp(-3)))
    assert scores["d2"] == pytest.approx(math.log(1 / 6) + math.log(5 / 12) + math.log(0.3 + math.exp(-2)))
    assert scores["d3"] == pytest.approx(math.log(5 / 18) + math.log(4 / 9) + math.log(0.3 + math.exp(-1)))
    # A one-term query gets no proximity term at all.
    tiny.setitem(feedback.CONFIG, "prox_weight", 0.0)
    plain = _scores("apple")
    tiny.setitem(feedback.CONFIG, "prox_weight", 1.0)
    assert _scores("apple") == plain


def test_first_pass_fusion_matches_hand_computation(tiny):
    # Query likelihood ranks "apple cherry" d3, d1, d2 (Dirichlet test above);
    # the pool arrives as d2, d1, d3. RRF with k = 60, ranks from 1.
    tiny.setitem(feedback.CONFIG, "smoothing", "dirichlet")
    tiny.setitem(feedback.CONFIG, "mu", 2.0)
    tiny.setitem(feedback.CONFIG, "first_pass_rrf", 1.0)
    pool = ["d2", "d1", "d3"]
    fused = feedback.score_candidates("apple cherry", pool, 3)
    assert dict(fused) == pytest.approx({"d3": 1 / 61 + 1 / 63, "d1": 2 / 62, "d2": 1 / 63 + 1 / 61})
    # d3 and d2 tie exactly (and beat d1, as 1/x is convex); the tie keeps the query-likelihood order.
    assert [d for d, _ in fused] == ["d3", "d2", "d1"]
    tiny.setitem(feedback.CONFIG, "first_pass_rrf", 0.5)
    assert [d for d, _ in feedback.score_candidates("apple cherry", pool, 3)] == ["d3", "d1", "d2"]
    tiny.setitem(feedback.CONFIG, "first_pass_rrf", 1000.0)
    assert [d for d, _ in feedback.score_candidates("apple cherry", pool, 3)] == pool


def test_jelinek_mercer_matches_hand_computation(tiny):
    # P(w|D) = (1 - lambda) c(w,D)/|D| + lambda P(w|C), lambda = 0.5
    tiny.setitem(feedback.CONFIG, "smoothing", "jm")
    tiny.setitem(feedback.CONFIG, "jm_lambda", 0.5)
    scores = _scores("apple cherry")
    assert scores["d1"] == pytest.approx(math.log(1 / 2) + math.log(1 / 6))  # 1/3+1/6, 0+1/6
    assert scores["d2"] == pytest.approx(math.log(1 / 6) + math.log(5 / 12))  # 0+1/6, 1/4+1/6
    assert scores["d3"] == pytest.approx(math.log(7 / 24) + math.log(5 / 12))  # 1/8+1/6, 1/4+1/6


def test_two_stage_matches_hand_computation(tiny):
    # P(w|D) = (1 - lambda) * dirichlet(mu) + lambda P(w|C), mu = 2, lambda = 0.5
    tiny.setitem(feedback.CONFIG, "smoothing", "two_stage")
    tiny.setitem(feedback.CONFIG, "mu", 2.0)
    tiny.setitem(feedback.CONFIG, "jm_lambda", 0.5)
    scores = _scores("apple cherry")
    assert scores["d1"] == pytest.approx(math.log(13 / 30) + math.log(7 / 30))  # 4/15+1/6, 1/15+1/6


def test_length_prior_adds_weighted_log_length(tiny):
    tiny.setitem(feedback.CONFIG, "smoothing", "dirichlet")
    tiny.setitem(feedback.CONFIG, "mu", 2.0)
    tiny.setitem(feedback.CONFIG, "length_prior", 0.5)
    scores = _scores("apple cherry")
    assert scores["d1"] == pytest.approx(math.log(8 / 15) + math.log(2 / 15) + 0.5 * math.log(1 + 3))


def test_dir_plus_adds_the_lower_bound_for_matched_terms(tiny):
    tiny.setitem(feedback.CONFIG, "smoothing", "dirichlet")
    tiny.setitem(feedback.CONFIG, "mu", 2.0)
    tiny.setitem(feedback.CONFIG, "dir_plus_delta", 0.05)
    scores = _scores("apple cherry")
    # each matched term adds log(1 + delta / (mu P(q|C))) = log(1 + 0.05 / (2/3)) = log(1.075)
    assert scores["d1"] == pytest.approx(math.log(8 / 15) + math.log(2 / 15) + math.log(1.075))  # apple only
    assert scores["d3"] == pytest.approx(math.log(5 / 18) + math.log(4 / 9) + 2 * math.log(1.075))  # both


def test_idf_weighted_query_likelihood_matches_hand_computation(tiny):
    tiny.setitem(feedback.CONFIG, "smoothing", "dirichlet")
    tiny.setitem(feedback.CONFIG, "mu", 2.0)
    tiny.setitem(feedback.CONFIG, "query_idf_power", 1.0)
    # cf(banana) = 2, cf(cherry) = 3, |C| = 9 -> weights ln 4.5 and ln 3, rescaled to average 1
    idf_b, idf_c = math.log(9 / 2), math.log(9 / 3)
    w_b, w_c = 2 * idf_b / (idf_b + idf_c), 2 * idf_c / (idf_b + idf_c)
    scores = _scores("banana cherry")
    # d2 = "banana cherry": P(banana|d2) = (1 + 2·2/9)/4 = 13/36, P(cherry|d2) = (1 + 2·3/9)/4 = 5/12
    assert scores["d2"] == pytest.approx(w_b * math.log(13 / 36) + w_c * math.log(5 / 12))


def test_query_filler_words_are_dropped_only_when_asked(tmp_path, monkeypatch):
    for key, value in PLAIN_ANALYSIS.items():
        monkeypatch.setitem(feedback.CONFIG, key, value)
    feedback.prepare(_write_corpus(tmp_path / "c.jsonl", [("d1", "the cat sat"), ("d2", "two kinds of dog")]))
    model = feedback._MODEL
    assert model.query_terms("what kinds of cat", drop_stopwords=True) == ["kinds", "cat"]
    assert model.query_terms("what kinds of cat", drop_stopwords=True, skip=QUERY_FILLER) == ["cat"]
    assert model.query_terms("kinds", drop_stopwords=True, skip=QUERY_FILLER) == ["kinds"]


def test_query_stopwords_are_dropped_and_restored_if_nothing_else_is_left(tmp_path, monkeypatch):
    for key, value in PLAIN_ANALYSIS.items():
        monkeypatch.setitem(feedback.CONFIG, key, value)
    feedback.prepare(_write_corpus(tmp_path / "c.jsonl", [("d1", "the cat sat"), ("d2", "a dog ran")]))
    model = feedback._MODEL
    assert model.query_terms("what is the cat", drop_stopwords=True) == ["cat"]
    assert model.query_terms("the", drop_stopwords=True) == ["the"]
    assert model.query_terms("zebra", drop_stopwords=True) == []


def test_edge_cases_are_deterministic_and_never_duplicate(tiny):
    # No usable query term: every score ties, so the given order is kept.
    assert [d for d, _ in feedback.score_candidates("zebra", ["d2", "d1", "d3"], 3)] == ["d2", "d1", "d3"]
    ids = [d for d, _ in feedback.score_candidates("apple", ["d1", "d1", "d3", "not_in_corpus"], 10)]
    assert sorted(ids) == ["d1", "d3", "not_in_corpus"]
    assert feedback.score_candidates("apple", ["d1", "d2"], 0) == []


PORTER_EXAMPLES = {
    # Porter (1980), step-by-step examples, run through the whole algorithm
    "caresses": "caress", "ponies": "poni", "ties": "ti", "caress": "caress", "cats": "cat",
    "feed": "feed", "agreed": "agre", "plastered": "plaster", "bled": "bled", "motoring": "motor",
    "sing": "sing", "conflated": "conflat", "troubled": "troubl", "sized": "size", "hopping": "hop",
    "tanned": "tan", "falling": "fall", "hissing": "hiss", "fizzed": "fizz", "failing": "fail",
    "filing": "file", "happy": "happi", "sky": "sky", "relational": "relat", "conditional": "condit",
    "rational": "ration", "generalizations": "gener", "oscillators": "oscil", "vietnamization": "vietnam",
    "electrical": "electr", "hopeful": "hope", "goodness": "good", "adjustable": "adjust",
    "replacement": "replac", "adjustment": "adjust", "dependent": "depend", "adoption": "adopt",
    "communism": "commun", "activate": "activ", "effective": "effect", "bowdlerize": "bowdler",
    "probate": "probat", "rate": "rate", "cease": "ceas", "controll": "control", "roll": "roll",
}


@pytest.mark.parametrize("word,stem", sorted(PORTER_EXAMPLES.items()))
def test_porter_stemmer_examples(word, stem):
    assert porter_stem(word) == stem


def test_s_stemmer_rules():
    assert [s_stem(w) for w in ["studies", "doses", "cats", "virus", "glass", "is"]] == [
        "study", "dose", "cat", "virus", "glass", "is"
    ]


def test_analyzer_splits_letter_digit_runs_and_flags_stopwords():
    analyzer = Analyzer(stemmer="none", split_alnum=True)
    assert analyzer.terms("SARS-CoV2 covid19 2019-nCoV", drop_stopwords=False) == [
        "sars", "cov", "2", "covid", "19", "2019", "ncov"
    ]
    porter = Analyzer(stemmer="porter", split_alnum=True)
    assert porter.terms("What is the origin of COVID-19?", drop_stopwords=True) == ["origin", "covid", "19"]
    assert porter.terms("vaccines vaccinated", drop_stopwords=True) == ["vaccin", "vaccin"]


def test_ascii_fold_maps_latin_letters_and_keeps_token_boundaries():
    assert ascii_fold("Müller café naïve Søren Straße") == "Muller cafe naive Soren Strasse"
    assert ascii_fold("plain ascii text") == "plain ascii text"
    folded = Analyzer(stemmer="none", split_alnum=False, fold_accents=True)
    plain = Analyzer(stemmer="none", split_alnum=False)
    assert folded.terms("Müller", drop_stopwords=False) == ["muller"]
    assert plain.terms("Müller", drop_stopwords=False) == ["m", "ller"]
    # Curly apostrophes, dashes and other scripts still separate tokens exactly as without folding.
    for text in ["don’t", "state–of–the–art", "α-helix", "plain text"]:
        assert folded.terms(text, drop_stopwords=False) == plain.terms(text, drop_stopwords=False)


def test_accent_folding_lets_an_ascii_query_match_an_accented_document(tmp_path, monkeypatch):
    for key, value in PLAIN_ANALYSIS.items():
        monkeypatch.setitem(feedback.CONFIG, key, value)
    monkeypatch.setitem(feedback.CONFIG, "fold_accents", True)
    feedback.prepare(_write_corpus(tmp_path / "c.jsonl", [("d1", "a note on wine"), ("d2", "a note by Müller")]))
    assert feedback._MODEL.query_terms("Muller", drop_stopwords=True) == ["muller"]
    assert [d for d, _ in feedback.score_candidates("Muller", ["d1", "d2"], 2)] == ["d2", "d1"]


@pytest.mark.parametrize("stemmer", ["porter", "s", "none"])
@pytest.mark.parametrize("split_alnum", [True, False])
@pytest.mark.parametrize("drop_doc_stopwords", [True, False])
def test_collection_counts_equal_the_sum_of_per_document_counts(stemmer, split_alnum, drop_doc_stopwords):
    """prepare() aggregates counts per raw word type; that shortcut must give
    exactly what analysing every document one by one gives."""
    corpus = load_corpus(TOY_CORPUS)
    model = CollectionModel.from_corpus(corpus, Analyzer(stemmer, split_alnum), drop_doc_stopwords)
    summed = Counter()
    total = 0
    for doc_id, _text in corpus:
        counts, length = model.doc_stats(doc_id)
        summed.update(counts)
        total += length
    assert summed == model.term_counts
    assert total == model.collection_length
    doc_freq = Counter()
    for doc_id, _text in corpus:
        doc_freq.update(set(model.doc_stats(doc_id)[0]))
    assert doc_freq == model.doc_freq
    assert model.doc_freq_total == sum(doc_freq.values())
