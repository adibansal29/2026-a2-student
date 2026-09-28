"""
tests/test_bench_matches_harness.py -- experiments/bench.py must report
exactly what harness/run_harness.py reports for the same submission and
data, and must feed relevance_model_feedback() exactly the same practice
seeds; otherwise every tuning decision made with the bench is suspect.
"""
import math
import os

import submission.feedback as feedback
from experiments.bench import Bench, Dataset, aggregate
from harness import run_harness

TOY_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "toy")
TOY_PATHS = [
    os.path.join(TOY_DIR, name)
    for name in ("corpus.jsonl", "queries_dev.tsv", "qrels_dev.txt", "candidates_dev.jsonl")
]


def _record_feedback_calls(monkeypatch):
    calls = []
    original = feedback.relevance_model_feedback

    def recording(query, pseudo_relevant_doc_ids, candidate_doc_ids, k=10):
        calls.append((query, tuple(pseudo_relevant_doc_ids), tuple(candidate_doc_ids), k))
        return original(query, pseudo_relevant_doc_ids, candidate_doc_ids, k)

    monkeypatch.setattr(feedback, "relevance_model_feedback", recording)
    return calls


def test_bench_matches_harness_numbers_on_toy_set():
    summary = run_harness.run(*TOY_PATHS)
    agg = aggregate(Bench(Dataset(*TOY_PATHS), conditions=["practice25", "practice50"]).evaluate({}))

    assert math.isclose(agg["A_ndcg"], summary["score_candidates_ndcg@10"], abs_tol=1e-12)
    assert math.isclose(agg["A_map"], summary["score_candidates_map@10"], abs_tol=1e-12)
    assert math.isclose(agg["B_ndcg"], summary["clean_feedback_ndcg@10"], abs_tol=1e-12)
    for level, cond in ((0.25, "practice25"), (0.5, "practice50")):
        assert math.isclose(agg[f"{cond}_ndcg"], summary["noisy_feedback_ndcg@10_by_level"][level], abs_tol=1e-12)
    assert math.isclose(agg["practice_retention"], summary["practice_retention_ratio"], abs_tol=1e-12)


def test_bench_feeds_the_same_practice_seeds_as_the_harness(monkeypatch):
    calls = _record_feedback_calls(monkeypatch)
    run_harness.run(*TOY_PATHS)
    harness_calls = sorted(calls)
    calls.clear()
    Bench(Dataset(*TOY_PATHS), conditions=["practice25", "practice50"]).evaluate({})
    assert sorted(calls) == harness_calls
