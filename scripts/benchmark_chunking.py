"""Benchmark character or token chunk configurations on training-derived validation only."""

import argparse
import hashlib
import json
import platform
import subprocess
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from clauselens.chunking import chunk_document
from clauselens.chunking_eval import (
    chunk_overlap_lengths,
    chunk_statistics,
    span_metrics,
    validation_partition,
)
from clauselens.data import load_contracts
from clauselens.token_chunking import chunk_document_tokens
from clauselens.tokenization import BGE_FILES, BGE_MODEL, BGE_REVISION, LocalTokenizer

ROOT = Path(__file__).resolve().parents[1]


def fingerprint(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/CUADv1.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=["characters", "tokens"], default="characters"
    )
    parser.add_argument("--tokenizer-directory", type=Path)
    parser.add_argument("--sizes", nargs="+", type=int)
    parser.add_argument("--overlap-percent", nargs="+", type=int)
    parser.add_argument("--validation-percent", type=int, default=20)
    args = parser.parse_args()
    args.sizes = args.sizes or (
        [128, 256, 512] if args.mode == "tokens" else [500, 1000, 2000, 4000]
    )
    args.overlap_percent = args.overlap_percent or (
        [10, 20] if args.mode == "tokens" else [0, 10, 20]
    )
    tokenizer_started = time.perf_counter()
    if args.mode == "tokens" and args.tokenizer_directory is None:
        parser.error(
            "token mode requires --tokenizer-directory (no implicit downloads)"
        )
    tokenizer = (
        LocalTokenizer.bge(args.tokenizer_directory)
        if args.tokenizer_directory
        else None
    )
    tokenizer_load_seconds = time.perf_counter() - tokenizer_started
    if args.mode == "tokens" and any(
        not tokenizer.special_tokens < s <= tokenizer.max_input_tokens
        for s in args.sizes
    ):
        parser.error("token budgets must exceed special tokens and fit the model limit")
    if any(s <= 0 for s in args.sizes):
        parser.error("sizes must be positive")
    if any(not 0 <= p < 100 for p in args.overlap_percent):
        parser.error("overlap percentages must be between 0 and 99")
    if not 0 < args.validation_percent < 100:
        parser.error("validation percentage must be between 1 and 99")
    if args.output.resolve() == args.dataset.resolve():
        parser.error("output must not overwrite the dataset")
    started = time.perf_counter()
    dataset_hash = fingerprint(args.dataset.read_bytes())
    fit, validation = validation_partition(
        load_contracts(str(args.dataset)), args.validation_percent
    )
    if not validation:
        parser.error("validation partition is empty")
    # Stable ordering makes all deterministic results independent of input order.
    validation.sort(key=lambda c: c["title"])
    spans_by_title = {}
    for contract in validation:
        spans = []
        for qa in contract["qas"]:
            for answer in qa["answers"]:
                start = answer["answer_start"]
                answer_text = answer["text"]
                if (
                    type(start) is not int
                    or start < 0
                    or not answer_text
                    or contract["text"][start : start + len(answer_text)] != answer_text
                ):
                    raise ValueError("invalid validation answer annotation")
                spans.append((start, start + len(answer_text)))
        spans_by_title[contract["title"]] = spans
    if len(spans_by_title) != len(validation):
        raise ValueError("validation document titles must be unique")
    results = []
    for size in args.sizes:
        for percent in args.overlap_percent:
            run_started = time.perf_counter()
            capacity = (
                size - tokenizer.special_tokens if args.mode == "tokens" else size
            )
            overlap = capacity * percent // 100
            lengths, counts, metrics, token_lengths = [], [], [], []
            measured_overlaps: dict[str, list[int]] = {
                "characters": [],
                "original_document_tokens": [],
                "retokenized_content_tokens": [],
            }
            for contract in validation:
                if args.mode == "tokens":
                    chunks = chunk_document_tokens(
                        contract["title"],
                        contract["text"],
                        tokenizer=tokenizer,
                        token_budget=size,
                        overlap=overlap,
                    )
                else:
                    chunks = chunk_document(
                        contract["title"],
                        contract["text"],
                        chunk_size=size,
                        overlap=overlap,
                    )
                if tokenizer:
                    token_lengths.extend(tokenizer.count(c.text) for c in chunks)
                    for key, values in chunk_overlap_lengths(
                        contract["text"], chunks, tokenizer
                    ).items():
                        measured_overlaps[key].extend(values)
                lengths.extend(len(c.text) for c in chunks)
                counts.append(len(chunks))
                metrics.append(span_metrics(spans_by_title[contract["title"]], chunks))
            totals = {
                key: sum(m[key] for m in metrics)
                for key in (
                    "answer_spans",
                    "fully_contained",
                    "partial_only",
                    "uncovered",
                    "not_fully_contained",
                )
            }
            total = totals["answer_spans"]
            for key, count in list(totals.items()):
                if key != "answer_spans":
                    rate_key = (
                        "containment_rate"
                        if key == "fully_contained"
                        else f"{key}_rate"
                    )
                    totals[rate_key] = count / total if total else None
            totals["mean_best_overlap_fraction"] = (
                sum(
                    (m["mean_best_overlap_fraction"] or 0) * m["answer_spans"]
                    for m in metrics
                )
                / total
                if total
                else None
            )
            results.append(
                {
                    "chunk_size": size,
                    "overlap_percent": percent,
                    "overlap_characters": overlap
                    if args.mode == "characters"
                    else None,
                    "requested_overlap_original_tokens": overlap
                    if args.mode == "tokens"
                    else None,
                    "measured_overlap_statistics": {
                        "adjacent_pairs": len(measured_overlaps["characters"]),
                        **{
                            key: {
                                name.removeprefix("length_"): value
                                for name, value in chunk_statistics(values, []).items()
                                if name.startswith("length_")
                            }
                            for key, values in measured_overlaps.items()
                        },
                        "original_tokens_above_requested": sum(
                            n > overlap
                            for n in measured_overlaps["original_document_tokens"]
                        )
                        if args.mode == "tokens"
                        else None,
                        "original_tokens_below_requested": sum(
                            n < overlap
                            for n in measured_overlaps["original_document_tokens"]
                        )
                        if args.mode == "tokens"
                        else None,
                        "retokenized_tokens_above_requested": sum(
                            n > overlap
                            for n in measured_overlaps["retokenized_content_tokens"]
                        )
                        if args.mode == "tokens"
                        else None,
                    }
                    if tokenizer
                    else None,
                    "token_budget": size if args.mode == "tokens" else None,
                    "token_length_statistics": chunk_statistics(token_lengths, counts)
                    if tokenizer
                    else None,
                    "token_budget_violations": sum(
                        n
                        > (
                            size
                            if args.mode == "tokens"
                            else tokenizer.max_input_tokens
                        )
                        for n in token_lengths
                    )
                    if tokenizer
                    else None,
                    "metrics": totals,
                    "statistics": chunk_statistics(lengths, counts),
                    "execution_seconds": time.perf_counter() - run_started,
                }
            )
    code_paths = [
        "pyproject.toml",
        "uv.lock",
        "scripts/benchmark_chunking.py",
        "src/clauselens/chunking.py",
        "src/clauselens/chunking_eval.py",
        "src/clauselens/tokenization.py",
        "src/clauselens/token_chunking.py",
        "src/clauselens/data.py",
    ]
    report = {
        "schema_version": 3,
        "tokenizers_version": version("tokenizers"),
        "tokenizer_load_seconds": tokenizer_load_seconds,
        "tokenizer": {
            "model": BGE_MODEL,
            "revision": BGE_REVISION,
            "artifact_sha256": BGE_FILES,
            "max_input_tokens": tokenizer.max_input_tokens,
            "special_tokens": tokenizer.special_tokens,
        }
        if tokenizer
        else None,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "dataset_sha256": dataset_hash,
        "git_sha": git("rev-parse", "HEAD"),
        "working_tree_dirty": bool(git("status", "--porcelain")),
        "source_sha256": {p: fingerprint((ROOT / p).read_bytes()) for p in code_paths},
        "python_version": platform.python_version(),
        "configuration": {
            "chunk_sizes": args.sizes,
            "mode": args.mode,
            "overlap_basis": "original-document content-token indices"
            if args.mode == "tokens"
            else "characters",
            "overlap_percentages": args.overlap_percent,
            "overlap_rounding": "floor",
            "overlap_boundary_rounding": "toward group start; strict forward progress"
            if args.mode == "tokens"
            else None,
            "validation_percent": args.validation_percent,
        },
        "partition": {
            "held_out_rule": "int(sha256(title),16) % 100 < 20; excluded from evaluation",
            "validation_rule": "int(sha256('clauselens-validation-v1\\0' + title),16) % 100 < validation_percent; original train only",
            "fit_count": len(fit),
            "validation_count": len(validation),
            "validation_titles_sha256": fingerprint(
                json.dumps(
                    [c["title"] for c in validation],
                    ensure_ascii=True,
                    separators=(",", ":"),
                ).encode()
            ),
        },
        "results": results,
        "execution_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(results)} configurations to {args.output}")


if __name__ == "__main__":
    main()
