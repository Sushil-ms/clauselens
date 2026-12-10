"""Exact, contract-scoped cosine ranking with deterministic ID tie-breaking."""

import math
from dataclasses import dataclass

from clauselens.chunking import Chunk
from clauselens.embeddings import unit_vector


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk: Chunk
    score: float


class InMemoryIndex:
    def __init__(self, chunks: list[Chunk], vectors: list[list[float]]):
        if len(chunks) != len(vectors):
            raise ValueError("one embedding per chunk is required")
        if len({c.chunk_id for c in chunks}) != len(chunks):
            raise ValueError("duplicate chunk IDs")
        self.dimension: int | None = None
        self._documents: dict[str, list[tuple[Chunk, tuple[float, ...]]]] = {}
        for chunk, vector in zip(chunks, vectors):
            normalized = unit_vector(vector)
            if self.dimension is not None and len(normalized) != self.dimension:
                raise ValueError("inconsistent embedding dimensions")
            self.dimension = len(normalized)
            self._documents.setdefault(chunk.document_id, []).append(
                (chunk, tuple(normalized))
            )

    def search(
        self, query: list[float], *, document_id: str, k: int
    ) -> list[SearchHit]:
        if type(k) is not int or k <= 0:
            raise ValueError("k must be a positive integer")
        if not isinstance(document_id, str) or not document_id:
            raise ValueError("a contract document_id is required")
        query = unit_vector(query)
        if self.dimension is not None and len(query) != self.dimension:
            raise ValueError("query dimension does not match index")
        hits = [
            SearchHit(
                c, max(-1.0, min(1.0, math.fsum(a * b for a, b in zip(query, v))))
            )
            for c, v in self._documents.get(document_id, [])
        ]
        return sorted(hits, key=lambda hit: (-hit.score, hit.chunk.chunk_id))[:k]
