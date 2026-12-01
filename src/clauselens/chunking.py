"""Annotation-independent fixed-size chunks in source character coordinates."""

import hashlib
import json
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Chunk:
    """A source slice with zero-based start and exclusive end character offsets."""

    chunk_id: str
    document_id: str
    start: int
    end: int
    text: str


def chunk_document(
    document_id: str, text: str, *, chunk_size: int, overlap: int = 0
) -> list[Chunk]:
    """Slice text without normalization, using stride ``chunk_size - overlap``.

    Sizes count Python string characters, not bytes or model tokens. Empty text
    returns no chunks. The final chunk may be shorter; no padding is added.
    IDs are versioned SHA-256 hashes of document identity, source, and offsets.
    """
    if not isinstance(document_id, str) or not isinstance(text, str):
        raise TypeError("document_id and text must be strings")
    if not document_id:
        raise ValueError("document_id must not be empty")
    for name, value in (("chunk_size", chunk_size), ("overlap", overlap)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} must be an integer")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    source_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    chunks = []
    for start in range(0, len(text), chunk_size - overlap):
        end = min(start + chunk_size, len(text))
        identity = json.dumps(
            ["clauselens-chunk-v1", document_id, source_hash, start, end],
            ensure_ascii=True,
            separators=(",", ":"),
        )
        chunk_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        chunks.append(Chunk(chunk_id, document_id, start, end, text[start:end]))
        if end == len(text):
            break
    return chunks
