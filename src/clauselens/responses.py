"""Atomic response validation against selected evidence and original source."""

from clauselens._strict_json import load_json
from clauselens.context import GroundedRequest
from clauselens.rag_models import (
    AbstentionReason,
    Answer,
    AnswerState,
    Citation,
    ResponseValidationError,
)


def parse_response(
    raw: str,
    *,
    request: GroundedRequest,
    document_id: str,
    source: str,
    max_response_bytes: int = 65536,
) -> Answer:
    """Validate provenance, not semantic entailment. No repair or quote searching.

    All citations must validate before an Answer is returned. Absolute offsets
    disambiguate repeated quotes; model-supplied chunk metadata is forbidden.
    """
    if type(request) is not GroundedRequest:
        raise ResponseValidationError("invalid application request")
    request.__post_init__()
    if (
        type(source) is not str
        or type(document_id) is not str
        or not document_id.strip()
    ):
        raise ResponseValidationError("invalid application source")
    payload = load_json(request.user, max_bytes=1048576)
    if payload["document_id"] != document_id:
        raise ResponseValidationError("request contract mismatch")
    evidence = {e.label: e for e in request.evidence}
    for item in evidence.values():
        c = item.hit.chunk
        if (
            c.document_id != document_id
            or c.end > len(source)
            or source[c.start : c.end] != c.text
        ):
            raise ResponseValidationError("evidence and original source disagree")
    data = load_json(raw, max_bytes=max_response_bytes)
    if type(data) is not dict or set(data) != {
        "document_id",
        "state",
        "text",
        "citations",
        "reason",
    }:
        raise ResponseValidationError("invalid response fields")
    if type(data["document_id"]) is not str or data["document_id"] != document_id:
        raise ResponseValidationError("response contract mismatch")
    if (
        type(data["state"]) is not str
        or type(data["text"]) is not str
        or type(data["citations"]) is not list
    ):
        raise ResponseValidationError("invalid response field types")
    if data["state"] == "abstained":
        if (
            data["text"] != ""
            or data["citations"]
            or data["reason"] != "insufficient_evidence"
        ):
            raise ResponseValidationError("contradictory abstention")
        return Answer(
            document_id,
            AnswerState.ABSTAINED,
            reason=AbstentionReason.INSUFFICIENT_EVIDENCE,
        )
    if (
        data["state"] != "answered"
        or data["reason"] is not None
        or not data["text"].strip()
        or not data["citations"]
    ):
        raise ResponseValidationError("invalid or uncited answer")
    citations: list[Citation] = []
    for value in data["citations"]:
        if type(value) is not dict or set(value) != {
            "evidence_label",
            "start",
            "end",
            "quote",
        }:
            raise ResponseValidationError("invalid citation fields")
        label = value["evidence_label"]
        if type(label) is not str or label not in evidence:
            raise ResponseValidationError("citation references unselected evidence")
        citation = Citation(
            evidence[label], value["start"], value["end"], value["quote"]
        )
        if source[citation.start : citation.end] != citation.quote:
            raise ResponseValidationError("citation and original source disagree")
        citations.append(citation)
    return Answer(document_id, AnswerState.ANSWERED, data["text"], tuple(citations))
