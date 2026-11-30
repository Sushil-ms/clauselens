# Codex instructions

Read and follow `CLAUDE.md` before working in this repository. It remains the
source of truth for project conventions, data handling, split rules, and guardrails.

Preserve the learner/assistant ownership boundary: the learner implements core
algorithms (chunking, retrieval, evaluation metrics, and fine-tuning data prep).
Codex assists with scaffolding, tests, debugging, and infrastructure. For core
logic, provide TODO stubs, tests, and guidance unless explicitly asked to implement it.

Use Python 3.12 and uv with the project `.venv`. See `README.md` for setup and
validation commands. Preserve the existing five-test and six-data-check baseline.
