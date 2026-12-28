"""Immutable RAG values; construction errors are not evidence abstentions."""

import math
from dataclasses import dataclass
from enum import Enum

from clauselens.chunking import Chunk
from clauselens.retrieval import SearchHit


class ResponseValidationError(ValueError):
    """Invalid response structure or citation, distinct from insufficient evidence."""


def _text(value: object, name: str) -> None:
    if type(value) is not str or not value.strip():
        raise ResponseValidationError(f"{name} must be a nonblank string")


def _span(start: object, end: object) -> None:
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ResponseValidationError(
            "expected integer half-open span 0 <= start < end"
        )


@dataclass(frozen=True, slots=True)
class Evidence:
    label: str
    hit: SearchHit

    def __post_init__(self) -> None:
        _text(self.label, "label")
        if type(self.hit) is not SearchHit or type(self.hit.chunk) is not Chunk:
            raise ResponseValidationError(
                "evidence requires a SearchHit containing a Chunk"
            )
        c = self.hit.chunk
        _text(c.chunk_id, "chunk_id")
        _text(c.document_id, "document_id")
        # Whitespace-only source text is valid and must survive unchanged.
        if type(c.text) is not str:
            raise ResponseValidationError("chunk text must be a string")
        _span(c.start, c.end)
        if len(c.text) != c.end - c.start:
            raise ResponseValidationError("chunk text length must match its span")
        if (
            type(self.hit.score) not in (int, float)
            or not -1 <= self.hit.score <= 1
            or not math.isfinite(self.hit.score)
        ):
            raise ResponseValidationError(
                "evidence score must be a finite cosine similarity"
            )


@dataclass(frozen=True, slots=True)
class Citation:
    evidence: Evidence
    start: int
    end: int
    quote: str

    def __post_init__(self) -> None:
        if type(self.evidence) is not Evidence:
            raise ResponseValidationError("citation requires Evidence")
        _span(self.start, self.end)
        c = self.evidence.hit.chunk
        if not c.start <= self.start < self.end <= c.end:
            raise ResponseValidationError("citation must lie inside its evidence")
        if (
            type(self.quote) is not str
            or self.quote != c.text[self.start - c.start : self.end - c.start]
        ):
            raise ResponseValidationError("quote must match the exact source slice")


class AnswerState(Enum):
    ANSWERED = "answered"
    ABSTAINED = "abstained"


class AbstentionReason(Enum):
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


@dataclass(frozen=True, slots=True)
class Answer:
    document_id: str
    state: AnswerState
    text: str = ""
    citations: tuple[Citation, ...] = ()
    reason: AbstentionReason | None = None

    def __post_init__(self) -> None:
        _text(self.document_id, "document_id")
        if type(self.state) is not AnswerState or type(self.text) is not str:
            raise ResponseValidationError("invalid answer state or text")
        if type(self.citations) is not tuple or any(
            type(c) is not Citation for c in self.citations
        ):
            raise ResponseValidationError(
                "citations must be a tuple of Citation values"
            )
        if any(
            c.evidence.hit.chunk.document_id != self.document_id for c in self.citations
        ):
            raise ResponseValidationError(
                "citations must belong to the answer contract"
            )
        if self.state is AnswerState.ANSWERED:
            _text(self.text, "answer text")
            if not self.citations or self.reason is not None:
                raise ResponseValidationError(
                    "answered results require citations and no abstention reason"
                )
        elif (
            self.text != ""
            or self.citations
            or type(self.reason) is not AbstentionReason
        ):
            raise ResponseValidationError(
                "abstentions require a reason, empty text, and no citations"
            )
