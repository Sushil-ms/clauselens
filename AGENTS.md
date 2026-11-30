# Codex instructions

Read and follow `CLAUDE.md` before working in this repository. It remains the
source of truth for project conventions, data handling, split rules, and guardrails.

Preserve the learner/assistant ownership boundary: the learner implements core
algorithms (chunking, retrieval, evaluation metrics, and fine-tuning data prep).
Codex assists with scaffolding, tests, debugging, and infrastructure. For core
logic, provide TODO stubs, tests, and guidance unless explicitly asked to implement it.

Use Python 3.12 and uv with the project `.venv`. See `README.md` for setup and
validation commands. Run `./scripts/verify.sh` after changes: formatting, linting,
and all existing and newly added tests must pass. When CUAD is available, also run
`./scripts/verify.sh --cuad` and preserve all six passing dataset checks.
