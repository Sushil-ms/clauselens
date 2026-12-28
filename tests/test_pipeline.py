import json
import runpy
import socket
import traceback
from pathlib import Path

import pytest

from clauselens.chunking import Chunk
from clauselens.llm import FakeLLM
from clauselens.pipeline import (
    InvalidApplicationInput,
    InvalidModelOutput,
    Outcome,
    ProviderFailure,
    RAGPipeline,
)
from clauselens.retrieval import InMemoryIndex, SearchHit

SOURCE = "SECRET contract."
CHUNK = Chunk("id", "doc", 0, len(SOURCE), SOURCE)
RESPONSE = json.dumps(
    {
        "document_id": "doc",
        "state": "answered",
        "text": "Cited answer.",
        "citations": [
            {"evidence_label": "E1", "start": 0, "end": len(SOURCE), "quote": SOURCE}
        ],
        "reason": None,
    }
)


class Embedder:
    def __init__(self, events):
        self.events = events

    def embed_queries(self, texts):
        self.events.append("embedding")
        return [[1, 0]]

    def embed_documents(self, texts):
        return [[1, 0] for _ in texts]


class Counter:
    def count_request(self, *, system, user):
        return len(system) + len(user) + 10


def make(
    *,
    events=None,
    llm=None,
    retriever=None,
    chunks=(CHUNK,),
    sources=None,
    window=10000,
    clock=None,
    embedder=None,
):
    events = [] if events is None else events

    class RecordingLLM:
        def generate(self, *, system, user):
            events.append("generation")
            return RESPONSE

    return RAGPipeline(
        embedder=embedder or Embedder(events),
        retriever=retriever or InMemoryIndex(list(chunks), [[1, 0] for _ in chunks]),
        llm=llm or RecordingLLM(),
        counter=Counter(),
        sources={"doc": SOURCE} if sources is None else sources,
        chunks=chunks,
        context_window_tokens=window,
        reserved_output_tokens=100,
        **({"clock": clock} if clock else {}),
    )


def test_success_order_telemetry_and_dependency_substitution():
    events = []
    ticks = iter(range(100))
    result = make(events=events, clock=lambda: next(ticks)).run(
        document_id="doc", question="SECRET question"
    )
    assert events == ["embedding", "generation"]
    assert [t.stage for t in result.telemetry.stages] == [
        "preflight",
        "embedding",
        "retrieval",
        "source_validation",
        "context",
        "generation",
        "response_validation",
    ]
    assert all(t.seconds == 1 for t in result.telemetry.stages)
    assert result.telemetry.outcome is Outcome.ANSWERED
    assert result.telemetry.retrieved_chunks == result.telemetry.selected_chunks == 1
    assert result.telemetry.input_tokens > 0
    assert "SECRET" not in repr(result.telemetry)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"document_id": "unknown", "question": "q"},
        {"document_id": "doc", "question": " "},
        {"document_id": "doc", "question": "q", "k": True},
        {"document_id": "doc", "question": "q", "k": 0},
        {"document_id": "doc", "question": "q" * 20000},
    ],
)
def test_invalid_input_precedes_expensive_inference(kwargs):
    events = []
    with pytest.raises(InvalidApplicationInput) as exc:
        make(events=events).run(**kwargs)
    assert not events
    assert exc.value.telemetry.outcome is Outcome.INVALID_INPUT


@pytest.mark.parametrize("empty", ["manifest", "index", "budget"])
def test_no_usable_evidence_skips_generation(empty):
    events = []
    kwargs = {"events": events}
    if empty == "manifest":
        kwargs["chunks"] = ()
    if empty == "index":
        kwargs["retriever"] = InMemoryIndex([], [])
    if empty == "budget":
        from clauselens.context import assemble_context

        base = assemble_context(
            document_id="doc",
            question="q",
            hits=(),
            counter=Counter(),
            context_window_tokens=10000,
            reserved_output_tokens=100,
        )
        kwargs["window"] = base.input_tokens + 100
    result = make(**kwargs).run(document_id="doc", question="q")
    assert result.telemetry.outcome is Outcome.ABSTAINED
    assert "generation" not in events
    if empty == "manifest":
        assert not events


class Broken:
    def generate(self, **kwargs):
        raise RuntimeError("SECRET raw provider response")

    def embed_queries(self, texts):
        raise RuntimeError("SECRET embeddings")

    def search(self, *args, **kwargs):
        raise RuntimeError("SECRET retrieval")


@pytest.mark.parametrize("dependency", ["llm", "embedder", "retriever"])
def test_provider_errors_are_sanitized_without_retries(dependency):
    with pytest.raises(ProviderFailure) as exc:
        make(**{dependency: Broken()}).run(
            document_id="doc", question="SECRET question"
        )
    assert exc.value.__context__ is None
    assert "SECRET" not in "".join(traceback.format_exception(exc.value))
    assert exc.value.telemetry.outcome is Outcome.PROVIDER_FAILURE


@pytest.mark.parametrize(
    "raw",
    [
        "SECRET invalid JSON",
        RESPONSE.replace('"E1"', '"E999"'),
        RESPONSE.replace('"doc"', '"other"'),
        RESPONSE.replace('"start": 0', '"start": 1'),
    ],
)
def test_invalid_output_never_returns_answer(raw, caplog, capsys):
    question = "SECRET question"
    with pytest.raises(InvalidModelOutput) as exc:
        make(llm=FakeLLM(raw)).run(document_id="doc", question=question)
    assert exc.value.__context__ is None
    assert "SECRET" not in "".join(traceback.format_exception(exc.value))
    assert not caplog.text
    assert capsys.readouterr().out == ""


def test_model_abstention_is_distinct():
    raw = json.dumps(
        {
            "document_id": "doc",
            "state": "abstained",
            "text": "",
            "citations": [],
            "reason": "insufficient_evidence",
        }
    )
    result = make(llm=FakeLLM(raw)).run(document_id="doc", question="q")
    assert result.telemetry.outcome is Outcome.ABSTAINED
    assert "generation" in [t.stage for t in result.telemetry.stages]


@pytest.mark.parametrize(
    "chunk",
    [
        Chunk("foreign", "other", 0, 1, "x"),
        Chunk("id", "doc", 0, len(SOURCE), "x" * len(SOURCE)),
        Chunk("unregistered", "doc", 0, len(SOURCE), SOURCE),
    ],
)
def test_retriever_cannot_bypass_manifest_or_scope(chunk):
    class BadRetriever:
        def search(self, *args, **kwargs):
            return [SearchHit(chunk, 1)]

    events = []
    with pytest.raises(InvalidApplicationInput):
        make(retriever=BadRetriever(), events=events).run(
            document_id="doc", question="q"
        )
    assert "generation" not in events


def test_source_snapshot_and_contract_isolation():
    sources = {"doc": SOURCE, "other": "other"}
    foreign = Chunk("other-id", "other", 0, 5, "other")
    pipeline = make(sources=sources, chunks=(CHUNK, foreign))
    sources["doc"] = "changed"
    result = pipeline.run(document_id="doc", question="q")
    assert result.telemetry.retrieved_chunks == 1
    assert result.answer.citations[0].evidence.hit.chunk is CHUNK


@pytest.mark.parametrize(
    "kwargs", [{"sources": {"doc": "wrong"}}, {"chunks": (CHUNK, CHUNK)}, {"window": 0}]
)
def test_invalid_manifest_and_configuration_before_inference(kwargs):
    events = []
    with pytest.raises(ValueError):
        make(events=events, **kwargs)
    assert events == []


def test_demo_is_offline_and_explicitly_simulated(monkeypatch, capsys):
    def deny(*args, **kwargs):
        raise AssertionError("network used")

    monkeypatch.setattr(socket.socket, "connect", deny)
    runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/demo_rag.py"),
        run_name="__main__",
    )
    output = capsys.readouterr().out
    for text in [
        "SIMULATION",
        "Valid answer:",
        "No evidence:",
        "Fabricated citation: rejected",
        "Malformed output: rejected",
        "Contract isolation:",
    ]:
        assert text in output


@pytest.mark.parametrize("vectors", [[], [[0, 0]], [[float("nan"), 1]], [[1], [1]]])
def test_invalid_embedding_output_is_provider_failure(vectors):
    class InvalidEmbedder:
        def embed_queries(self, texts):
            return vectors

    with pytest.raises(ProviderFailure):
        make(embedder=InvalidEmbedder()).run(document_id="doc", question="q")


def test_telemetry_is_immutable_and_not_shared_between_calls():
    from dataclasses import FrozenInstanceError

    pipeline = make()
    a = pipeline.run(document_id="doc", question="q")
    b = pipeline.run(document_id="doc", question="q")
    assert a.answer == b.answer
    assert a.telemetry.stages is not b.telemetry.stages
    assert type(a.telemetry.stages) is tuple
    with pytest.raises(FrozenInstanceError):
        a.telemetry.selected_chunks = 20


def test_generation_failure_retains_only_aggregate_counts():
    with pytest.raises(ProviderFailure) as exc:
        make(llm=Broken()).run(document_id="doc", question="q")
    t = exc.value.telemetry
    assert t.retrieved_chunks == t.selected_chunks == 1
    assert t.input_tokens > 0
    assert t.stages[-1].stage == "generation"


@pytest.mark.parametrize(
    "changes",
    [
        {"stages": []},
        {"stages": ([],)},
        {"outcome": "answered"},
        {"selected_chunks": 2},
        {"retrieved_chunks": True},
        {"input_tokens": -1},
        {"reserved_output_tokens": 0},
    ],
)
def test_telemetry_constructor_rejects_mutable_or_invalid_values(changes):
    from dataclasses import replace

    result = make().run(document_id="doc", question="q")
    with pytest.raises(ValueError):
        replace(result.telemetry, **changes)


@pytest.mark.parametrize("seconds", [-1, float("nan"), float("inf"), True])
def test_invalid_durations_are_not_fabricated_as_zero(seconds):
    from clauselens.pipeline import StageTiming

    with pytest.raises(ValueError):
        StageTiming("embedding", seconds)


def test_result_rejects_contradictory_telemetry():
    from dataclasses import replace

    result = make().run(document_id="doc", question="q")
    with pytest.raises(ValueError):
        replace(result, telemetry=replace(result.telemetry, outcome=Outcome.ABSTAINED))
