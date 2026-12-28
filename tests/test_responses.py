import json
import traceback
from dataclasses import FrozenInstanceError, replace

import pytest

from clauselens.chunking import Chunk
from clauselens.context import assemble_context
from clauselens.rag_models import AnswerState, ResponseValidationError
from clauselens.responses import parse_response
from clauselens.retrieval import SearchHit


class Counter:
    def count_request(self, *, system: str, user: str) -> int:
        return len(system) + len(user) + 10


SOURCE = " \r\nCAFÉ e\u0301 가\t SAME SAME "


@pytest.fixture
def grounded():
    return assemble_context(
        document_id="doc",
        question="Question?",
        hits=[
            SearchHit(Chunk("first", "doc", 0, len(SOURCE), SOURCE), 0.8),
            SearchHit(Chunk("second", "doc", 3, 7, SOURCE[3:7]), 0.5),
        ],
        counter=Counter(),
        context_window_tokens=10000,
        reserved_output_tokens=100,
    )


def citation(**changes):
    return {"evidence_label": "E1", "start": 3, "end": 7, "quote": "CAFÉ", **changes}


def response(**changes):
    return {
        "document_id": "doc",
        "state": "answered",
        "text": "The cited clause.",
        "citations": [citation()],
        "reason": None,
        **changes,
    }


def parse(data, grounded, **kwargs):
    return parse_response(
        json.dumps(data), request=grounded, document_id="doc", source=SOURCE, **kwargs
    )


def test_valid_multiple_citations_preserve_original_objects(grounded):
    result = parse(
        response(citations=[citation(), citation(evidence_label="E2")]), grounded
    )
    assert result.state is AnswerState.ANSWERED
    for c, e in zip(result.citations, grounded.evidence):
        assert c.evidence is e
        assert c.evidence.hit is e.hit
        assert c.evidence.hit.chunk is e.hit.chunk
    with pytest.raises(FrozenInstanceError):
        result.text = "changed"


def test_exact_unicode_whitespace_and_whole_source(grounded):
    result = parse(
        response(citations=[citation(start=0, end=len(SOURCE), quote=SOURCE)]), grounded
    )
    assert result.citations[0].quote == SOURCE


def test_repeated_quotes_are_disambiguated_by_offsets(grounded):
    first = SOURCE.index("SAME")
    second = SOURCE.index("SAME", first + 1)
    result = parse(
        response(
            citations=[
                citation(start=first, end=first + 4, quote="SAME"),
                citation(start=second, end=second + 4, quote="SAME"),
            ]
        ),
        grounded,
    )
    assert [c.start for c in result.citations] == [first, second]
    bad = citation(quote="SAME")
    del bad["start"]
    with pytest.raises(ResponseValidationError):
        parse(response(citations=[bad]), grounded)


@pytest.mark.parametrize(
    "changes",
    [
        {"evidence_label": "missing"},
        {"evidence_label": []},
        {"quote": "CAFE"},
        {"start": 2},
        {"end": 8},
        {"start": True},
        {"end": 7.0},
        {"start": -1},
        {"start": 7, "end": 7},
        {"end": 1000},
        {"document_id": "other"},
        {"chunk_id": "forged"},
        {"score": 1},
    ],
)
def test_invalid_citations_are_atomic_failures(grounded, changes):
    with pytest.raises(ResponseValidationError):
        parse(response(citations=[citation(), citation(**changes)]), grounded)


def test_excluded_evidence_is_not_citable(grounded):
    one = assemble_context(
        document_id="doc",
        question="Question?",
        hits=[grounded.evidence[0].hit],
        counter=Counter(),
        context_window_tokens=10000,
        reserved_output_tokens=100,
    )
    with pytest.raises(ResponseValidationError):
        parse(response(citations=[citation(evidence_label="E2")]), one)


@pytest.mark.parametrize(
    "changes",
    [
        {"state": "unknown"},
        {"state": True},
        {"state": []},
        {"text": " "},
        {"text": []},
        {"citations": []},
        {"citations": {}},
        {"reason": "insufficient_evidence"},
        {"document_id": "other"},
        {"document_id": []},
        {"extra": "secret"},
    ],
)
def test_response_schema_and_uncited_answer_rejection(grounded, changes):
    with pytest.raises(ResponseValidationError):
        parse(response(**changes), grounded)


def test_abstention_is_a_result_not_failure(grounded):
    data = response(
        state="abstained", text="", citations=[], reason="insufficient_evidence"
    )
    assert parse(data, grounded).state is AnswerState.ABSTAINED
    for changes in [{"text": "Answer"}, {"citations": [citation()]}, {"reason": None}]:
        with pytest.raises(ResponseValidationError):
            parse({**data, **changes}, grounded)


@pytest.mark.parametrize(
    "raw",
    [
        "not JSON SECRET",
        "```json\n{}\n```",
        "{} trailing SECRET",
        "[]",
        "null",
        '{"state":"answered","state":"abstained"}',
        '{"x":{"secret":1,"secret":2}}',
        '{"x":NaN}',
        '{"x":Infinity}',
        '{"x":-Infinity}',
        '{"x":1e999}',
        '{"x":"\\ud800"}',
        "[" * 33 + "0" + "]" * 33,
    ],
)
def test_adversarial_json_is_rejected_without_disclosure(grounded, raw):
    with pytest.raises(ResponseValidationError) as exc:
        parse_response(raw, request=grounded, document_id="doc", source=SOURCE)
    assert "SECRET" not in str(exc.value)
    assert raw not in "".join(traceback.format_exception(exc.value))
    assert exc.value.__context__ is None


def test_duplicate_citation_key(grounded):
    raw = json.dumps(response()).replace('"start": 3', '"start": 0, "start": 3')
    with pytest.raises(ResponseValidationError):
        parse_response(raw, request=grounded, document_id="doc", source=SOURCE)


def test_byte_size_boundaries(grounded):
    raw = json.dumps(response(), ensure_ascii=False)
    size = len(raw.encode("utf-8"))
    assert parse_response(
        raw, request=grounded, document_id="doc", source=SOURCE, max_response_bytes=size
    )
    with pytest.raises(ResponseValidationError):
        parse_response(
            raw,
            request=grounded,
            document_id="doc",
            source=SOURCE,
            max_response_bytes=size - 1,
        )


@pytest.mark.parametrize(
    "source", ["changed", SOURCE.replace("CAFÉ", "CAFE"), SOURCE[:-1]]
)
def test_original_document_inconsistency(grounded, source):
    with pytest.raises(ResponseValidationError):
        parse_response(
            json.dumps(response()), request=grounded, document_id="doc", source=source
        )


def test_original_contract_identity(grounded):
    with pytest.raises(ResponseValidationError):
        parse_response(
            json.dumps(response()), request=grounded, document_id="other", source=SOURCE
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"evidence": []},
        {"input_tokens": True},
        {"reserved_output_tokens": 0},
        {"context_window_tokens": 1},
        {"system": "hostile"},
        {"user": "{}"},
    ],
)
def test_request_constructor_rejects_inconsistent_or_mutable_state(grounded, changes):
    with pytest.raises(ResponseValidationError):
        replace(grounded, **changes)


def test_request_rejects_duplicate_labels_and_cross_contract(grounded):
    a, b = grounded.evidence
    for evidence in [
        (a, replace(b, label=a.label)),
        (a, a),
        (
            replace(
                a, hit=replace(a.hit, chunk=replace(a.hit.chunk, document_id="other"))
            ),
        ),
    ]:
        with pytest.raises(ResponseValidationError):
            replace(grounded, evidence=evidence)


def test_empty_request_cannot_answer_but_can_abstain():
    req = assemble_context(
        document_id="doc",
        question="Question?",
        hits=[],
        counter=Counter(),
        context_window_tokens=10000,
        reserved_output_tokens=100,
    )
    with pytest.raises(ResponseValidationError):
        parse(response(), req)
    assert parse(
        response(
            state="abstained", text="", citations=[], reason="insufficient_evidence"
        ),
        req,
    )


@pytest.mark.parametrize("limit", [0, -1, True, 1.0, 1048577])
def test_invalid_response_size_configuration(grounded, limit):
    with pytest.raises(ValueError):
        parse(response(), grounded, max_response_bytes=limit)


def test_citation_quote_is_not_searched_or_normalized(grounded):
    for value in [
        citation(quote="café"),
        citation(quote="SAME"),
        citation(start=8, end=10, quote="é"),
    ]:
        with pytest.raises(ResponseValidationError):
            parse(response(citations=[value]), grounded)


def test_missing_fields_and_non_string_response(grounded):
    for name in response():
        data = response()
        del data[name]
        with pytest.raises(ResponseValidationError):
            parse(data, grounded)
    with pytest.raises(ResponseValidationError):
        parse_response(None, request=grounded, document_id="doc", source=SOURCE)


def test_request_rejects_output_reservation_consuming_entire_window(grounded):
    with pytest.raises(ResponseValidationError):
        replace(
            grounded,
            input_tokens=0,
            reserved_output_tokens=100,
            context_window_tokens=100,
        )
