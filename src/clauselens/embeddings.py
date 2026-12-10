"""Batched, budget-checked BGE embeddings; inference is injected for offline tests."""

import math
import time
from collections.abc import Callable
from typing import Protocol

from tokenizers import Encoding

from clauselens.tokenization import LocalTokenizer

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_queries(self, texts: list[str]) -> list[list[float]]: ...


def unit_vector(vector) -> list[float]:
    """Validate and normalize finite, nonzero numeric vectors."""
    if not vector or any(
        isinstance(x, bool) or not isinstance(x, (int, float)) for x in vector
    ):
        raise ValueError("vectors must be nonempty numeric sequences")
    if not all(math.isfinite(x) for x in vector):
        raise ValueError("vectors must be finite")
    scale = max(abs(x) for x in vector)
    if scale == 0:
        raise ValueError("vectors must have a finite nonzero norm")
    # Keep the norm away from subnormal rounding and overflow for finite inputs.
    scaled = [x / scale for x in vector]
    norm = math.hypot(*scaled)
    return [x / norm for x in scaled]


class BGEEmbedder:
    """CLS inference receives unpadded encodings; never truncates or rewrites text."""

    def __init__(
        self,
        tokenizer: LocalTokenizer,
        infer: Callable[[list[Encoding]], list[list[float]]],
        *,
        batch_size: int = 16,
        query_instruction: str = QUERY_INSTRUCTION,
    ):
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if not isinstance(query_instruction, str):
            raise TypeError("query_instruction must be a string")
        self.tokenizer, self.infer = tokenizer, infer
        self.batch_size, self.query_instruction = batch_size, query_instruction
        self.dimension: int | None = None
        self.last_run: dict = {}

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "")

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, self.query_instruction)

    def _embed(self, texts: list[str], prefix: str) -> list[list[float]]:
        started = time.perf_counter()
        self.last_run = {}
        if not isinstance(texts, list) or any(not isinstance(t, str) for t in texts):
            raise TypeError("texts must be a list of strings")
        if any(not t.strip() for t in texts):
            raise ValueError("embedding texts must not be empty or whitespace-only")
        self.tokenizer.backend.no_truncation()
        self.tokenizer.backend.no_padding()
        encodings = self.tokenizer.backend.encode_batch([prefix + t for t in texts])
        # Validate the whole request before any inference, including query prefix.
        if any(len(e.ids) > self.tokenizer.max_input_tokens for e in encodings):
            raise ValueError("input exceeds model token limit; truncation is forbidden")
        vectors, batch_seconds = [], []
        for offset in range(0, len(encodings), self.batch_size):
            batch = encodings[offset : offset + self.batch_size]
            batch_started = time.perf_counter()
            output = self.infer(batch)
            if len(output) != len(batch):
                raise ValueError("inference returned incorrect batch row count")
            for row in output:
                row = unit_vector(row)
                if self.dimension is not None and len(row) != self.dimension:
                    raise ValueError("inconsistent embedding dimensions")
                self.dimension = len(row)
                vectors.append(row)
            batch_seconds.append(time.perf_counter() - batch_started)
        elapsed = time.perf_counter() - started
        self.last_run = {
            "items": len(texts),
            "tokens": sum(len(e.ids) for e in encodings),
            "max_input_tokens": max((len(e.ids) for e in encodings), default=0),
            "token_limit_violations": 0,
            "seconds": elapsed,
            "batch_seconds": batch_seconds,
            "items_per_second": len(texts) / elapsed if elapsed and texts else None,
        }
        return vectors
