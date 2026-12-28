import math
from dataclasses import FrozenInstanceError, replace

import pytest

from clauselens.chunking import Chunk
from clauselens.llm import LLM, FakeLLM
from clauselens.rag_models import (
    AbstentionReason,
    Answer,
    AnswerState,
    Citation,
    Evidence,
    ResponseValidationError,
)
from clauselens.retrieval import SearchHit


@pytest.fixture
def evidence():
    text = " \r\nCAFÉ e\u0301 가\t "
    return Evidence("E1", SearchHit(Chunk("id", "doc", 10, 10 + len(text), text), 0.5))


@pytest.fixture
def citation(evidence):
    c = evidence.hit.chunk
    return Citation(evidence, c.start, c.end, c.text)


def test_exact_unicode_half_open_citation(evidence, citation):
    assert citation.quote == evidence.hit.chunk.text
    assert Citation(evidence, 10, 11, " ").quote == " "
    assert Citation(evidence, evidence.hit.chunk.end - 1, evidence.hit.chunk.end, " ")
    assert Citation(evidence, 13, 17, "CAFÉ").quote == "CAFÉ"


@pytest.mark.parametrize(
    "start,end", [(10, 10), (11, 10), (9, 11), (10, 100), (True, 12), (10, 12.0)]
)
def test_invalid_citation_spans(evidence, start, end):
    with pytest.raises(ResponseValidationError):
        Citation(evidence, start, end, "x")


@pytest.mark.parametrize("quote", ["CAFE", "café", "", None, ["CAFÉ"]])
def test_quote_is_exact_not_normalized(evidence, quote):
    with pytest.raises(ResponseValidationError):
        Citation(evidence, 13, 17, quote)


def test_nested_values_and_collections_are_immutable(citation):
    answer = Answer("doc", AnswerState.ANSWERED, "A cited answer.", (citation,))
    for value, field, replacement in [
        (answer, "text", "changed"),
        (citation, "quote", "changed"),
        (citation.evidence, "label", "changed"),
        (citation.evidence.hit, "score", 0),
        (citation.evidence.hit.chunk, "text", "changed"),
    ]:
        with pytest.raises(FrozenInstanceError):
            setattr(value, field, replacement)
    with pytest.raises(TypeError):
        answer.citations[0] = citation
    assert hash(answer)
    assert not hasattr(answer, "__dict__")


@pytest.mark.parametrize(
    "changes",
    [
        {"state": "answered"},
        {"state": None},
        {"text": " "},
        {"text": None},
        {"citations": ()},
        {"citations": []},
        {"citations": ([],)},
        {"reason": AbstentionReason.INSUFFICIENT_EVIDENCE},
        {"document_id": "other"},
    ],
)
def test_invalid_answered_states(citation, changes):
    answer = Answer("doc", AnswerState.ANSWERED, "Answer", (citation,))
    with pytest.raises(ResponseValidationError):
        replace(answer, **changes)


def test_abstention_is_not_a_validation_failure():
    result = Answer(
        "doc", AnswerState.ABSTAINED, reason=AbstentionReason.INSUFFICIENT_EVIDENCE
    )
    assert result.reason is AbstentionReason.INSUFFICIENT_EVIDENCE
    assert result.text == "" and result.citations == ()
    with pytest.raises(ResponseValidationError):
        Answer("doc", AnswerState.ABSTAINED)


@pytest.mark.parametrize(
    "changes",
    [
        {"text": "answer"},
        {"text": " "},
        {"reason": "insufficient_evidence"},
        {"reason": ValueError("invalid")},
    ],
)
def test_contradictory_abstentions(changes):
    result = Answer(
        "doc", AnswerState.ABSTAINED, reason=AbstentionReason.INSUFFICIENT_EVIDENCE
    )
    with pytest.raises(ResponseValidationError):
        replace(result, **changes)


def test_abstention_cannot_contain_citations(citation):
    with pytest.raises(ResponseValidationError):
        Answer(
            "doc",
            AnswerState.ABSTAINED,
            citations=(citation,),
            reason=AbstentionReason.INSUFFICIENT_EVIDENCE,
        )


@pytest.mark.parametrize(
    "score", [True, math.nan, math.inf, -math.inf, 1.1, -1.1, "0.5"]
)
def test_evidence_rejects_invalid_scores(evidence, score):
    with pytest.raises(ResponseValidationError):
        Evidence("E1", replace(evidence.hit, score=score))


@pytest.mark.parametrize(
    "changes",
    [
        {"text": []},
        {"text": "short"},
        {"start": True},
        {"document_id": ""},
        {"chunk_id": []},
    ],
)
def test_evidence_rejects_mutable_or_invalid_chunk_fields(evidence, changes):
    with pytest.raises(ResponseValidationError):
        Evidence(
            "E1", replace(evidence.hit, chunk=replace(evidence.hit.chunk, **changes))
        )


def test_evidence_types_and_labels(evidence):
    for label, hit in [
        ("", evidence.hit),
        ([], evidence.hit),
        ("E1", []),
        ("E1", SearchHit([], 0)),
    ]:
        with pytest.raises(ResponseValidationError):
            Evidence(label, hit)
    with pytest.raises(ResponseValidationError):
        Citation([], 0, 1, "a")


def test_whitespace_source_is_preserved():
    evidence = Evidence("E1", SearchHit(Chunk("id", "doc", 0, 3, " \t\n"), -1))
    assert Citation(evidence, 0, 3, " \t\n").quote == " \t\n"


def test_fake_llm_is_deterministic_and_injectable():
    model: LLM = FakeLLM('{"state":"abstained"}')
    assert (
        model.generate(system="instructions", user="question")
        == model.generate(system="different", user="untrusted text")
        == '{"state":"abstained"}'
    )
    with pytest.raises(FrozenInstanceError):
        model.response = "changed"
    with pytest.raises(TypeError):
        FakeLLM([])
    with pytest.raises(TypeError):
        model.generate(system=[], user="question")
    # Malformed output is allowed so later parser tests can simulate bad providers.
    assert FakeLLM("invalid JSON").generate(system="", user="") == "invalid JSON"


@pytest.mark.parametrize("score", [-(10**1000), 10**1000])
def test_out_of_range_integer_scores_raise_validation_error(evidence, score):
    with pytest.raises(ResponseValidationError):
        Evidence("E1", replace(evidence.hit, score=score))


@pytest.mark.parametrize("score", [-1.0, 0, 1.0])
def test_cosine_score_endpoints_are_valid(evidence, score):
    assert Evidence("E1", replace(evidence.hit, score=score)).hit.score == score


@pytest.mark.parametrize("document_id", ["", " \t", None, []])
def test_answer_requires_contract_identity(citation, document_id):
    with pytest.raises(ResponseValidationError):
        Answer(document_id, AnswerState.ANSWERED, "Answer", (citation,))


def test_mutable_citation_collection_is_rejected_without_aliasing(citation):
    citations = [citation]
    with pytest.raises(ResponseValidationError):
        Answer("doc", AnswerState.ANSWERED, "Answer", citations)
    result = Answer("doc", AnswerState.ANSWERED, "Answer", tuple(citations))
    citations.clear()
    assert result.citations == (citation,)


def test_fake_llm_can_be_used_through_an_independent_provider():
    class LocalProvider:
        def generate(self, *, system: str, user: str) -> str:
            return "local response"

    def call(provider: LLM) -> str:
        return provider.generate(system="instructions", user="question")

    assert call(LocalProvider()) == "local response"
    assert call(FakeLLM("fixture response")) == "fixture response"
