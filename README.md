# ClauseLens

A learning and portfolio project for a contract-review assistant that answers
questions about commercial contracts and cites the exact supporting clause.
Answers are intended to be evaluated against lawyer-labelled CUAD annotations.
This is not legal advice.

Currently implemented: CUAD loading, clause category extraction, a deterministic
contract-level train/test split, offset-preserving fixed-size chunking, and dataset
integrity and exploration checks. Retrieval and answer generation are not implemented yet.

## Document chunking

```python
from clauselens.chunking import chunk_document

chunks = chunk_document("contract-123", original_text, chunk_size=1000, overlap=200)
assert all(c.text == original_text[c.start:c.end] for c in chunks)
```

Sizes and zero-based offsets count Python string characters; `end` is exclusive.
The example parameters are illustrative, not tuned recommendations. Chunking uses
only the document ID and source text, never questions, categories, or gold answers.
The immutable typed `Chunk` stores `chunk_id`, `document_id`, `start`, `end`, and
`text`. No whitespace normalization, trimming, padding, or newline conversion occurs.

Chunks advance by `chunk_size - overlap`; the final chunk may be shorter, and
processing stops when a chunk reaches the source end. Empty text returns no chunks.
Size must be a positive integer and overlap an integer in `[0, chunk_size)`;
booleans are rejected. A nonempty string document ID and string text are required.

IDs use SHA-256 over a versioned JSON tuple containing the document ID, a SHA-256
of the full UTF-8 source, and the start/end offsets. Identical inputs reproduce IDs
across runs; source edits invalidate IDs even for unchanged slices. The same source
span has the same ID across configurations. Callers must supply stable document IDs.

Limitations: boundaries may cut words, clauses, or Unicode grapheme sequences.
Character sizes do not enforce model token limits. Results are materialized in
memory and overlap duplicates text. This milestone adds no retrieval, tokenization,
clause-aware boundaries, or annotation-based chunk selection. Offsets refer to the
exact supplied Python string, not original file bytes or PDF coordinates.

## Setup

Install uv and ensure Python 3.12 is available. From the repository root:

```sh
uv sync --locked --extra dev
```

This installs the package and pinned development dependencies into `.venv`.
`.python-version` selects Python 3.12; `uv.lock` records resolved dependencies.

## Dataset

Place the CUAD v1 SQuAD-format dataset at `data/CUADv1.json`. The `data/` directory
is gitignored; never commit datasets or confidential user contracts.
Do not use CUAD's supplied `train_separate_questions.json` or `test.json` splits.

Preserve original contract whitespace because answer spans use character offsets.
Use the existing title-hash contract split and never train, tune, or select
hyperparameters on the test partition. See `CLAUDE.md` for the exact rules.

## Validation

Run from the repository root after setup:

```sh
./scripts/verify.sh
```

This syncs locked development dependencies, checks Ruff formatting and linting,
and runs all unit tests, including verification regression tests using synthetic
data. It does not require CUAD. GitHub Actions runs this same command on pushes
and pull requests using Python 3.12 and uv 0.11.1.

Optionally include all six checks against the local CUAD dataset:

```sh
./scripts/verify.sh --cuad
./scripts/verify.sh --cuad /path/to/CUADv1.json
```

The exploration script now exits successfully only when all six checks pass.
Missing files, failed checks, unfinished checks, and skipped checks produce a
nonzero exit status. You can also run it directly:

```sh
uv run --locked --extra dev python scripts/explore_cuad.py data/CUADv1.json
```

To apply formatting or run individual checks:

```sh
uv run --locked --extra dev ruff format src scripts tests
uv run --locked --extra dev ruff check src scripts tests
uv run --locked --extra dev pytest
```

Ruff is pinned in the development extra. Checks cover project Python code and
exclude the local dataset and upstream CUAD reference checkout.

## Development guidance

Read `CLAUDE.md` for engineering instructions and the learner/assistant ownership
boundary. `AGENTS.md` directs Codex to the same guidance. The learner implements
core algorithms; Codex assists with scaffolding, tests, debugging, and infrastructure.
