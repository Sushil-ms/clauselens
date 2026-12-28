# ClauseLens

Contract-review assistant: answer questions about a commercial contract and cite the exact clause, scored against lawyer-labelled ground truth. Built by Sushil (backend engineer moving into FDE / Applied AI roles) as a learning + portfolio project.

## Data

- CUAD v1 at `data/CUADv1.json` (gitignored, never commit it). 510 contracts, 41 clause categories, SQuAD format.
- One paragraph per contract; 41 qas per contract; `answers: []` means the clause is absent.
- Contract text keeps original whitespace. `answer_start` is a character offset, so never strip or normalize text before span checks.
- Do NOT use CUAD's own `train_separate_questions.json` / `test.json`.

## Train/test split (hard rule)

- Split by contract with `split_by_contract`: `int(sha256(title).hexdigest(), 16) % 100 < 20` → test.
- Never train, tune, or choose hyperparameters (chunk size, k, prompts) on the test split.
- Flag any code that could leak test contracts into training or tuning.

## Environment

- Python 3.12 in `.venv/` (`source .venv/bin/activate`). Install packages into the venv only.
- Run the data checks: `python scripts/explore_cuad.py data/CUADv1.json` (must stay 6/6 PASS).

## Repo layout

```
src/clauselens/   reusable code (data loading, chunking, retrieval, eval)
scripts/          runnable entry points
tests/            pytest
data/             gitignored
```

Grow into this layout; don't create empty folders.

## Conventions

- "Day N" / "Week N" are for chat only. File names, folders and commit messages describe what the code does (e.g. `src/clauselens/chunking.py`, "Add clause-aware chunker").
- Small, descriptive commits. From Week 2: one branch + PR per milestone; the PR description includes eval numbers (before → after).
- Pin library versions. Log every eval run with its config and git SHA.

## How to work with me

- Codex owns complete production implementations, including core algorithms, integration, infrastructure, and tests.
- Deliver fully implemented, strictly typed, deterministic code within the requested milestone. Preserve source integrity and backward compatibility.
- Learning, coding exercises, and interview preparation happen separately in ChatGPT. Do not assign exercises, quizzes, incomplete implementations, or learning TODOs.
- Explain architecture, implementation decisions, verification results, and limitations concisely.
- Don't change behaviour silently during refactors: the harness and tests must still pass.

## Product guardrails

- Every answer must cite the clause it came from. This is not legal advice.
- Treat user contracts as confidential; no training on user data without consent.
