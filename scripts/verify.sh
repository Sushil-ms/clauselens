#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

dataset=""
case "${1:-}" in
  "") ;;
  --cuad)
    if (( $# > 2 )); then
      echo "Usage: $0 [--cuad [dataset-path]]" >&2
      exit 2
    fi
    dataset="${2:-data/CUADv1.json}"
    if [[ ! -f "$dataset" ]]; then
      echo "CUAD dataset not found: $dataset" >&2
      exit 1
    fi
    ;;
  *)
    echo "Usage: $0 [--cuad [dataset-path]]" >&2
    exit 2
    ;;
esac

uv sync --locked --extra dev
uv run --locked --extra dev ruff format --check src scripts tests
uv run --locked --extra dev ruff check src scripts tests
uv run --locked --extra dev pytest

if [[ -n "$dataset" ]]; then
  uv run --locked --extra dev python scripts/explore_cuad.py "$dataset"
fi
