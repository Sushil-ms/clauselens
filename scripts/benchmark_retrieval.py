"""Local BGE contract-scoped retrieval on the existing validation partition only."""

import argparse
import hashlib
import json
import math
import platform
import subprocess
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from clauselens.bge_runtime import TorchBGEBackend
from clauselens.chunking_eval import validation_partition
from clauselens.data import load_contracts
from clauselens.embeddings import QUERY_INSTRUCTION, BGEEmbedder
from clauselens.retrieval import InMemoryIndex
from clauselens.retrieval_eval import RetrievalCase, retrieval_metrics
from clauselens.token_chunking import chunk_document_tokens
from clauselens.tokenization import BGE_MODEL, BGE_REVISION

ROOT = Path(__file__).resolve().parents[1]


def fingerprint(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def timing_summary(run: dict) -> dict:
    ordered = sorted(run["batch_seconds"])
    return {
        **run,
        "batch_count": len(ordered),
        "amortized_seconds_per_item": run["seconds"] / run["items"]
        if run["items"]
        else None,
        "batch_p50_seconds": ordered[math.ceil(0.50 * len(ordered)) - 1]
        if ordered
        else None,
        "batch_p95_seconds": ordered[math.ceil(0.95 * len(ordered)) - 1]
        if ordered
        else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/CUADv1.json")
    parser.add_argument("--model-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--token-budget", type=int, default=512)
    parser.add_argument("--overlap-percent", type=int, default=20)
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5, 10])
    args = parser.parse_args()
    if args.batch_size <= 0 or any(k <= 0 for k in args.ks):
        parser.error("batch size and ks must be positive")
    if not 2 < args.token_budget <= 512 or not 0 <= args.overlap_percent < 100:
        parser.error("invalid token budget or overlap percentage")
    if args.output.resolve() == args.dataset.resolve():
        parser.error("output cannot overwrite dataset")
    code_paths = [
        "pyproject.toml",
        "uv.lock",
        "scripts/benchmark_retrieval.py",
        "src/clauselens/bge_runtime.py",
        "src/clauselens/embeddings.py",
        "src/clauselens/retrieval.py",
        "src/clauselens/retrieval_eval.py",
        "src/clauselens/token_chunking.py",
        "src/clauselens/tokenization.py",
        "src/clauselens/data.py",
        "src/clauselens/chunking_eval.py",
    ]
    source_sha256 = {p: fingerprint((ROOT / p).read_bytes()) for p in code_paths}
    git_sha, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))
    started = time.perf_counter()
    dataset_sha = fingerprint(args.dataset.read_bytes())
    fit, validation = validation_partition(load_contracts(str(args.dataset)))
    validation.sort(key=lambda c: c["title"])
    if not validation or len({c["title"] for c in validation}) != len(validation):
        raise ValueError("validation must be nonempty with unique titles")
    load_started = time.perf_counter()
    backend = TorchBGEBackend(args.model_directory, device=args.device)
    model_load_seconds = time.perf_counter() - load_started
    embedder = BGEEmbedder(backend.tokenizer, backend, batch_size=args.batch_size)
    warmup_started = time.perf_counter()
    embedder.embed_documents(["A commercial contract."])
    embedder.embed_queries(["Which law applies?"])
    warmup_seconds = time.perf_counter() - warmup_started
    overlap = (
        (args.token_budget - backend.tokenizer.special_tokens)
        * args.overlap_percent
        // 100
    )
    chunks, questions, gold, document_ids = [], [], [], []
    chunk_started = time.perf_counter()
    for contract in validation:
        chunks.extend(
            chunk_document_tokens(
                contract["title"],
                contract["text"],
                tokenizer=backend.tokenizer,
                token_budget=args.token_budget,
                overlap=overlap,
            )
        )
        for qa in contract["qas"]:
            spans = []
            for answer in qa["answers"]:
                start, text = answer["answer_start"], answer["text"]
                if (
                    type(start) is not int
                    or start < 0
                    or not text
                    or contract["text"][start : start + len(text)] != text
                ):
                    raise ValueError("invalid validation answer annotation")
                spans.append((start, start + len(text)))
            questions.append(qa["question"])
            gold.append(tuple(spans))
            document_ids.append(contract["title"])
    chunk_seconds = time.perf_counter() - chunk_started
    document_vectors = embedder.embed_documents([c.text for c in chunks])
    document_timing = timing_summary(embedder.last_run)
    query_vectors = embedder.embed_queries(questions)
    query_timing = timing_summary(embedder.last_run)
    retrieval_started = time.perf_counter()
    index = InMemoryIndex(chunks, document_vectors)
    cases = [
        RetrievalCase(
            document_id,
            spans,
            tuple(index.search(vector, document_id=document_id, k=max(1, len(chunks)))),
        )
        for document_id, spans, vector in zip(document_ids, gold, query_vectors)
    ]
    retrieval_seconds = time.perf_counter() - retrieval_started
    metrics = retrieval_metrics(cases, args.ks)
    if source_sha256 != {p: fingerprint((ROOT / p).read_bytes()) for p in code_paths}:
        raise RuntimeError("benchmark source changed during execution; rerun")
    if dataset_sha != fingerprint(args.dataset.read_bytes()):
        raise RuntimeError("dataset changed during execution; rerun")
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "dataset_sha256": dataset_sha,
        "git_sha": git_sha,
        "working_tree_dirty": dirty,
        "source_sha256": source_sha256,
        "model": {
            "name": BGE_MODEL,
            "revision": BGE_REVISION,
            "artifact_sha256": backend.artifact_sha256,
            "pooling": "CLS",
            "normalization": "L2",
            "dtype": "float32",
            "dimension": embedder.dimension,
            "max_input_tokens": 512,
            "query_instruction": QUERY_INSTRUCTION,
            "passage_instruction": "",
        },
        "configuration": {
            "token_budget": args.token_budget,
            "overlap_percent": args.overlap_percent,
            "requested_overlap_original_tokens": overlap,
            "batch_size": args.batch_size,
            "ks": args.ks,
            "device_requested": args.device,
            "device_actual": backend.device,
            "ranking": "cosine descending, chunk_id ascending on exact ties",
            "scope": "contract",
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "versions": {
                name: version(name)
                for name in [
                    "torch",
                    "transformers",
                    "tokenizers",
                    "safetensors",
                    "numpy",
                ]
            },
            "torch_threads": backend.torch.get_num_threads(),
        },
        "partition": {
            "fit_contracts": len(fit),
            "validation_contracts": len(validation),
            "rule": "existing validation_partition v1; original held-out contracts excluded",
            "validation_titles_sha256": fingerprint(
                json.dumps(
                    [c["title"] for c in validation],
                    ensure_ascii=True,
                    separators=(",", ":"),
                ).encode()
            ),
        },
        "chunk_count": len(chunks),
        "metric_definitions": {
            "relevance": "one chunk fully contains a gold answer span; partial or union coverage is not relevant",
            "recall_at_k": "mean over answerable questions of annotations recalled / annotations for that question",
            "micro_annotation_recall_at_k": "annotations recalled across answerable questions / all answer annotations",
            "hit_at_k": "answerable questions with any recalled annotation / answerable questions",
            "mrr": "mean reciprocal first relevant rank over all answerable questions, full contract ranking; misses contribute zero",
            "mrr_at_k": "same denominator as full MRR, first ranks beyond k contribute zero",
            "unanswerable": "empty answers: counted and embedded, excluded from relevance denominators; no abstention claim",
            "duplicates": "repeated annotations retain their weight",
        },
        "metrics": metrics,
        "timing": {
            "model_load_seconds": model_load_seconds,
            "warmup_seconds": warmup_seconds,
            "chunk_seconds": chunk_seconds,
            "documents": document_timing,
            "queries": query_timing,
            "index_and_ranking_seconds": retrieval_seconds,
            "total_seconds": time.perf_counter() - started,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "metrics": metrics,
                "timing": {
                    "documents_per_second": document_timing["items_per_second"],
                    "queries_per_second": query_timing["items_per_second"],
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
