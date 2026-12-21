# Query Drift Arena: Language Models and Relevance Feedback

COL764 Assignment 2 explores a practical retrieval problem: **can query expansion
improve a ranking without drifting away from the user's intent?** The system
reranks a supplied candidate pool using a document language model, then estimates
a relevance model from feedback documents and reranks the same pool again.

The implementation includes the retrieval algorithms, configurable text analysis,
feedback robustness experiments, and tests. The assignment specification is in
[assignment2.pdf](assignment2.pdf); this page explains what the code does.

## What was implemented

- **Text analysis:** Porter stemming, optional light plural stemming, accent
  folding, letter/digit splitting and configurable query/document stopwords.
- **Document scoring:** query likelihood with Dirichlet, Jelinek-Mercer or
  two-stage smoothing, plus a SPUD-dir document-model alternative.
- **Relevance feedback:** RM1 and RM2 estimation, RM3 interpolation with the
  original query, expansion-term selection and cross-entropy reranking.
- **Robustness controls:** seed-document weighting, expansion-term support
  filters, optional proximity/centrality weighting and bootstrap estimates.
- **Retrieval refinements:** term proximity, a document-length prior, optional
  lead-field scoring and optional fusion with the original candidate order.

These are configurable alternatives. They are not all enabled simultaneously.

## How the current configuration works

```text
Corpus -- prepare() --> token counts, positions and collection statistics
Query + supplied candidates --> SPUD-dir score + proximity + length prior
Feedback seed --> relevance model --> conservative RM3 query expansion
Expanded query + same candidates --> final reranking
```

The active settings live in [`CONFIG`](submission/feedback.py). They use Porter
stemming and accent folding, SPUD-dir scoring, a proximity weight of `0.5`, and
a length-prior weight of `-0.25`. First-pass rank fusion and lead-field mixing
are currently disabled.

Feedback uses RM1 inside RM3, retaining an original-query weight of `0.9975`.
It keeps up to three expansion terms and requires support from at least three
seed documents. This deliberately conservative expansion limits the influence
of off-topic feedback. The same document scorer is used before and after
expansion, so disabling feedback reproduces the original ranking.

`prepare()` makes one collection-wide pass. Subsequent retrieval calls score
only the provided candidate documents; this project does not build a new
first-stage index or search the entire corpus for every query.

## Where to read the implementation

- [`submission/feedback.py`](submission/feedback.py): entry points and active configuration.
- [`submission/language_model.py`](submission/language_model.py): smoothing,
  SPUD, collection statistics and proximity scoring.
- [`submission/relevance_models.py`](submission/relevance_models.py): relevance
  models, interpolation and robustness controls.
- [`submission/text_analysis.py`](submission/text_analysis.py): tokenization and stemming.
- [`experiments/`](experiments/): parameter sweeps, scoring comparisons and
  query-drift experiments. These are development tools, not extra runtime stages.
- [`harness/`](harness/) and [`tests/`](tests/): evaluation and correctness checks.

## Run it locally

```sh
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest tests -q
python -m harness.run_harness --corpus data/toy/corpus.jsonl --queries data/toy/queries_dev.tsv --qrels data/toy/qrels_dev.txt --candidates data/toy/candidates_dev.jsonl --run-out runs/dev_run.trec --report-out runs/dev_report.json
```

The small hand-written toy collection is included for testing. Full corpora
and course candidate files are separate; see [data/README.md](data/README.md).
The harness produces a TREC run and a metrics JSON file. Toy results check the
implementation and should not be treated as evidence of real-corpus quality.

Tests cover the scoring formulas, relevance models, interface contracts and
edge cases. Query-drift experiments can compare configurations under the
provided practice noise mechanisms; they do not reveal the hidden grading setup.

## Requirements and supporting material

- [Assignment specification](assignment2.pdf) and [TeX source](assignment2.tex).
- [Interface contract](docs/SUBMISSION_INTERFACE.md).
- [Relevance-feedback formulas](docs/RELEVANCE_FEEDBACK_PRIMER.md).
- [Grading and evaluation rules](docs/GRADING.md).
- [Original starter guide](docs/STARTER_README.md).

Reports, duplicate submissions, downloaded corpora and generated experiment
outputs are kept out of Git. Implementation and reproducibility code remain here.
