# ClauseLens

A learning and portfolio project for a contract-review assistant that answers
questions about commercial contracts and cites the exact supporting clause.
Answers are intended to be evaluated against lawyer-labelled CUAD annotations.
This is not legal advice.

Currently implemented: CUAD loading, clause category extraction, a deterministic
contract-level train/test split, and dataset integrity and exploration checks.
Chunking, retrieval, and answer generation are not implemented yet.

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
uv run --locked --extra dev pytest
uv run --locked --extra dev python scripts/explore_cuad.py data/CUADv1.json
```

The current baseline is five passing pytest tests and six passing dataset checks.
Unit tests use synthetic data; the exploration command requires the local CUAD
file. Inspect its output for `6/6 PASS`: the current script does not return a
nonzero exit status when checks fail.

## Development guidance

Read `CLAUDE.md` for engineering instructions and the learner/assistant ownership
boundary. `AGENTS.md` directs Codex to the same guidance. The learner implements
core algorithms; Codex assists with scaffolding, tests, debugging, and infrastructure.
