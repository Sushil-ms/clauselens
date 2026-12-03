"""Annotation-independent token windows mapped back to exact source slices."""

import hashlib
import json
from bisect import bisect_right

from clauselens.chunking import Chunk
from clauselens.tokenization import OffsetTokenizer


def chunk_document_tokens(
    document_id: str,
    text: str,
    *,
    tokenizer: OffsetTokenizer,
    token_budget: int,
    overlap: int = 0,
) -> list[Chunk]:
    """Budget includes special tokens; overlap counts content tokens.

    Overlap targets original-document token indices, not the tokenization of
    shared text on its own. Overlapping source offsets form indivisible groups.
    Group rounding and forward progress can change realized overlap in either
    direction; re-tokenized shared text has no requested-overlap upper bound.
    Re-encode each source slice and shrink by whole groups until it fits. Raise
    if an indivisible group cannot fit. Token-ignored gaps belong to the preceding
    window; leading/trailing ignored characters are preserved, never decoded.
    """
    if not isinstance(document_id, str) or not isinstance(text, str):
        raise TypeError("document_id and text must be strings")
    if not document_id:
        raise ValueError("document_id must not be empty")
    if type(token_budget) is not int or type(overlap) is not int:
        raise TypeError("token_budget and overlap must be integers")
    capacity = token_budget - tokenizer.special_tokens
    if not tokenizer.special_tokens < token_budget <= tokenizer.max_input_tokens:
        raise ValueError(
            "budget must exceed special tokens and fit the model input limit"
        )
    if not 0 <= overlap < capacity:
        raise ValueError("overlap must satisfy 0 <= overlap < content capacity")
    if not text:
        return []
    offsets = tokenizer.offsets(text)
    # Each group stores [source start, source end, exclusive original token end].
    # Positive source overlap is transitive; touching intervals remain separate.
    groups: list[list[int]] = []
    previous_start = -1
    for token_index, (start, end) in enumerate(offsets):
        if not 0 <= start < end <= len(text) or start < previous_start:
            raise ValueError("tokenizer must provide ordered source offsets")
        previous_start = start
        if groups and start < groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], end)
            groups[-1][2] = token_index + 1
        else:
            groups.append([start, end, token_index + 1])
    # Boundary values count original tokens, not groups (Hangul may cost 2/3).
    token_boundaries = [0, *(group[2] for group in groups)]
    source_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    chunks = []
    index = 0
    while True:
        stop = bisect_right(token_boundaries, token_boundaries[index] + capacity) - 1
        # Try a single group even if its original cost exceeds capacity: the
        # actual re-encoded source slice is authoritative for the model budget.
        stop = min(len(groups), max(index + 1, stop))
        start = 0 if index == 0 else groups[index][0]
        while True:
            end = groups[stop][0] if stop < len(groups) else len(text)
            if tokenizer.count(text[start:end]) <= token_budget:
                break
            stop -= 1
            if stop <= index:
                raise ValueError(
                    "an indivisible source-offset group cannot fit the budget after retokenization"
                )
        identity = json.dumps(
            ["clauselens-chunk-v1", document_id, source_hash, start, end],
            ensure_ascii=True,
            separators=(",", ":"),
        )
        chunks.append(
            Chunk(
                hashlib.sha256(identity.encode()).hexdigest(),
                document_id,
                start,
                end,
                text[start:end],
            )
        )
        if end == len(text):
            break
        target = token_boundaries[stop] - overlap
        # Round toward the beginning of a group, then force strict progress.
        index = max(index + 1, bisect_right(token_boundaries, target) - 1)
    return chunks
