"""Training-only validation selection and annotation-based chunk evaluation."""

import hashlib
import math
from collections.abc import Iterable

from clauselens.chunking import Chunk
from clauselens.data import Contract, split_by_contract
from clauselens.tokenization import OffsetTokenizer


def chunk_overlap_lengths(
    text: str, chunks: list[Chunk], tokenizer: OffsetTokenizer
) -> dict[str, list[int]]:
    """Measure adjacent shared slices; re-tokenized counts exclude specials.

    Original token counts include every original token whose source span has
    positive intersection with the shared slice. With token-group boundaries,
    intersecting tokens are wholly inside it. Character cuts may intersect only
    part of a token. All tokens sharing a source span count separately.
    """
    offsets = tokenizer.offsets(text)
    lengths: dict[str, list[int]] = {
        "characters": [],
        "original_document_tokens": [],
        "retokenized_content_tokens": [],
    }
    for left, right in zip(chunks, chunks[1:]):
        start, end = max(left.start, right.start), min(left.end, right.end)
        lengths["characters"].append(max(0, end - start))
        lengths["original_document_tokens"].append(
            sum(a < end and b > start for a, b in offsets) if start < end else 0
        )
        lengths["retokenized_content_tokens"].append(
            tokenizer.count(text[start:end]) - tokenizer.special_tokens
            if start < end
            else 0
        )
    return lengths


def validation_partition(
    contracts: list[Contract], validation_percent: int = 20
) -> tuple[list[Contract], list[Contract]]:
    """Return fit/validation subsets of original train; exclude original test.

    Validation uses SHA-256('clauselens-validation-v1\\0' + title) % 100.
    The original title-hash split is applied first and is never modified.
    """
    if type(validation_percent) is not int or not 0 < validation_percent < 100:
        raise ValueError("validation_percent must be an integer between 1 and 99")
    train, _ = split_by_contract(contracts)
    fit, validation = [], []
    for contract in train:
        digest = hashlib.sha256(
            ("clauselens-validation-v1\0" + contract["title"]).encode("utf-8")
        ).hexdigest()
        target = validation if int(digest, 16) % 100 < validation_percent else fit
        target.append(contract)
    return fit, validation


def span_metrics(spans: Iterable[tuple[int, int]], chunks: list[Chunk]) -> dict:
    """Micro-average nonempty gold spans using half-open character intervals.

    Partial means positive intersection with some chunk but no full containment
    in any single chunk. Touching endpoints do not overlap. Every annotation
    counts once, including duplicate annotations. Invalid spans raise an error.
    """
    total = contained = partial = uncovered = 0
    best_overlap_sum = 0.0
    for start, end in spans:
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise ValueError("answer spans must have integer 0 <= start < end")
        intersections = [max(0, min(end, c.end) - max(start, c.start)) for c in chunks]
        best = max(intersections, default=0)
        total += 1
        contained += best == end - start
        partial += 0 < best < end - start
        uncovered += best == 0
        best_overlap_sum += best / (end - start)
    return {
        "answer_spans": total,
        "fully_contained": contained,
        "partial_only": partial,
        "uncovered": uncovered,
        "not_fully_contained": total - contained,
        "containment_rate": contained / total if total else None,
        "partial_only_rate": partial / total if total else None,
        "uncovered_rate": uncovered / total if total else None,
        "not_fully_contained_rate": (total - contained) / total if total else None,
        "mean_best_overlap_fraction": best_overlap_sum / total if total else None,
    }


def chunk_statistics(lengths: list[int], counts: list[int]) -> dict:
    """Character lengths and chunks/document; percentiles use nearest rank."""
    ordered = sorted(lengths)
    return {
        "chunk_count": len(lengths),
        "document_count": len(counts),
        "chunks_per_document_mean": sum(counts) / len(counts) if counts else None,
        "chunks_per_document_max": max(counts, default=0),
        "total_chunk_characters": sum(lengths),
        "length_min": min(lengths) if lengths else None,
        "length_mean": sum(lengths) / len(lengths) if lengths else None,
        "length_p50": ordered[math.ceil(0.50 * len(ordered)) - 1] if ordered else None,
        "length_p95": ordered[math.ceil(0.95 * len(ordered)) - 1] if ordered else None,
        "length_max": max(lengths) if lengths else None,
    }
