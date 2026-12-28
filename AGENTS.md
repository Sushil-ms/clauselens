# Codex instructions

Read and follow `CLAUDE.md` before working in this repository. It remains the
source of truth for project conventions, data handling, split rules, and guardrails.

Codex is responsible for complete production implementations, including core
algorithms, infrastructure, integration, and tests. Deliver strictly typed,
deterministic code within the approved milestone. Do not assign exercises,
quizzes, incomplete implementations, or learning TODOs.

Use Python 3.12 and uv with the project `.venv`. See `README.md` for setup and
validation commands. Run `./scripts/verify.sh` after changes: formatting, linting,
and all existing and newly added tests must pass. When CUAD is available, also run
`./scripts/verify.sh --cuad` and preserve all six passing dataset checks.
