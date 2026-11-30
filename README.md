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
