"""Injected contract-scoped orchestration with content-free telemetry."""

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Protocol, TypeVar

from clauselens.chunking import Chunk
from clauselens.context import RequestTokenCounter, assemble_context
from clauselens.embeddings import Embedder, unit_vector
from clauselens.llm import LLM
from clauselens.rag_models import (
    AbstentionReason,
    Answer,
    AnswerState,
    Evidence,
    ResponseValidationError,
)
from clauselens.responses import parse_response
from clauselens.retrieval import SearchHit


class Retriever(Protocol):
    def search(
        self, query: list[float], *, document_id: str, k: int
    ) -> list[SearchHit]: ...


class Outcome(Enum):
    ANSWERED = "answered"
    ABSTAINED = "insufficient_evidence"
    INVALID_INPUT = "invalid_application_input"
    INVALID_OUTPUT = "invalid_model_output"
    PROVIDER_FAILURE = "provider_failure"


@dataclass(frozen=True, slots=True)
class StageTiming:
    stage: str
    seconds: float

    def __post_init__(self) -> None:
        if type(self.stage) is not str or self.stage not in {
            "preflight",
            "embedding",
            "retrieval",
            "source_validation",
            "context",
            "generation",
            "response_validation",
        }:
            raise ValueError("invalid telemetry stage")
        if (
            type(self.seconds) not in (int, float)
            or not math.isfinite(self.seconds)
            or self.seconds < 0
        ):
            raise ValueError("invalid stage duration")


@dataclass(frozen=True, slots=True)
class RunTelemetry:
    outcome: Outcome
    stages: tuple[StageTiming, ...]
    retrieved_chunks: int
    selected_chunks: int
    input_tokens: int | None
    reserved_output_tokens: int

    def __post_init__(self) -> None:
        if (
            type(self.outcome) is not Outcome
            or type(self.stages) is not tuple
            or any(type(s) is not StageTiming for s in self.stages)
        ):
            raise ValueError("telemetry requires immutable typed values")
        if (
            any(
                type(n) is not int or n < 0
                for n in (self.retrieved_chunks, self.selected_chunks)
            )
            or self.selected_chunks > self.retrieved_chunks
        ):
            raise ValueError("invalid telemetry counts")
        if self.input_tokens is not None and (
            type(self.input_tokens) is not int or self.input_tokens < 0
        ):
            raise ValueError("invalid telemetry token count")
        if (
            type(self.reserved_output_tokens) is not int
            or self.reserved_output_tokens <= 0
        ):
            raise ValueError("invalid telemetry reservation")


@dataclass(frozen=True, slots=True)
class PipelineResult:
    answer: Answer
    telemetry: RunTelemetry

    def __post_init__(self) -> None:
        if type(self.answer) is not Answer or type(self.telemetry) is not RunTelemetry:
            raise ValueError("invalid pipeline result values")
        expected = (
            Outcome.ANSWERED
            if self.answer.state is AnswerState.ANSWERED
            else Outcome.ABSTAINED
        )
        if self.telemetry.outcome is not expected:
            raise ValueError("answer and telemetry outcome disagree")


class PipelineError(RuntimeError):
    """Sanitized failure; telemetry contains counts and times only."""

    def __init__(self, telemetry: RunTelemetry) -> None:
        super().__init__(telemetry.outcome.value)
        self.telemetry = telemetry


class InvalidApplicationInput(PipelineError):
    pass


class InvalidModelOutput(PipelineError):
    pass


class ProviderFailure(PipelineError):
    pass


T = TypeVar("T")


class RAGPipeline:
    """Query a prebuilt index. Its vectors must use the injected embedder's model.

    Sources and the indexed chunk manifest are snapshotted before any inference.
    Providers are explicit dependencies; no provider, retries, or logging is added.
    """

    def __init__(
        self,
        *,
        embedder: Embedder,
        retriever: Retriever,
        llm: LLM,
        counter: RequestTokenCounter,
        sources: Mapping[str, str],
        chunks: Sequence[Chunk],
        context_window_tokens: int,
        reserved_output_tokens: int,
        max_response_bytes: int = 65536,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if (
            type(context_window_tokens) is not int
            or type(reserved_output_tokens) is not int
            or not 0 < reserved_output_tokens < context_window_tokens
            or type(max_response_bytes) is not int
            or not 0 < max_response_bytes <= 1048576
        ):
            raise ValueError("invalid pipeline budget configuration")
        snapshot = dict(sources)
        if any(
            type(k) is not str or not k.strip() or type(v) is not str
            for k, v in snapshot.items()
        ):
            raise ValueError("invalid source manifest")
        manifest: dict[str, Chunk] = {}
        for c in chunks:
            Evidence("validation", SearchHit(c, 0))
            if (
                c.document_id not in snapshot
                or c.end > len(snapshot[c.document_id])
                or snapshot[c.document_id][c.start : c.end] != c.text
            ):
                raise ValueError("chunk and source manifest disagree")
            if c.chunk_id in manifest:
                raise ValueError("duplicate manifest chunk identity")
            manifest[c.chunk_id] = c
        self._sources = MappingProxyType(snapshot)
        self._chunks = MappingProxyType(manifest)
        self._embedder, self._retriever, self._llm, self._counter = (
            embedder,
            retriever,
            llm,
            counter,
        )
        self._window, self._reserve, self._max_response = (
            context_window_tokens,
            reserved_output_tokens,
            max_response_bytes,
        )
        self._clock = clock

    def run(self, *, document_id: str, question: str, k: int = 5) -> PipelineResult:
        stages: list[StageTiming] = []
        retrieved = selected = 0
        tokens: int | None = None

        def telemetry(outcome: Outcome) -> RunTelemetry:
            return RunTelemetry(
                outcome, tuple(stages), retrieved, selected, tokens, self._reserve
            )

        def timed(name: str, operation: Callable[[], T]) -> T:
            start = self._clock()
            try:
                return operation()
            finally:
                elapsed = self._clock() - start
                stages.append(StageTiming(name, elapsed))

        def provider(name: str, operation: Callable[[], T]) -> T:
            try:
                return timed(name, operation)
            except Exception:
                pass
            # Raise outside the handler so the provider's raw exception is not chained.
            raise ProviderFailure(telemetry(Outcome.PROVIDER_FAILURE))

        try:
            if (
                type(document_id) is not str
                or document_id not in self._sources
                or type(question) is not str
                or not question.strip()
                or type(k) is not int
                or k <= 0
            ):
                raise ValueError("invalid query")
            # Validate the question/instructions budget before expensive query inference.
            base = timed(
                "preflight",
                lambda: assemble_context(
                    document_id=document_id,
                    question=question,
                    hits=(),
                    counter=self._counter,
                    context_window_tokens=self._window,
                    reserved_output_tokens=self._reserve,
                ),
            )
            tokens = base.input_tokens
        except Exception:
            pass
        else:

            def abstain() -> PipelineResult:
                return PipelineResult(
                    Answer(
                        document_id,
                        AnswerState.ABSTAINED,
                        reason=AbstentionReason.INSUFFICIENT_EVIDENCE,
                    ),
                    telemetry(Outcome.ABSTAINED),
                )

            if not any(c.document_id == document_id for c in self._chunks.values()):
                return abstain()
            vectors = provider(
                "embedding", lambda: self._embedder.embed_queries([question])
            )
            try:
                if type(vectors) is not list or len(vectors) != 1:
                    raise ValueError("invalid embedding rows")
                vector = unit_vector(vectors[0])
            except Exception:
                pass
            else:
                hits = provider(
                    "retrieval",
                    lambda: self._retriever.search(
                        vector, document_id=document_id, k=k
                    ),
                )
                try:

                    def validate_hits() -> None:
                        if type(hits) is not list or len(hits) > k:
                            raise ValueError("invalid retrieval result")
                        for h in hits:
                            Evidence("validation", h)
                            if (
                                h.chunk.document_id != document_id
                                or self._chunks.get(h.chunk.chunk_id) != h.chunk
                            ):
                                raise ValueError("retrieval manifest mismatch")

                    timed("source_validation", validate_hits)
                    retrieved = len(hits)
                    request = timed(
                        "context",
                        lambda: assemble_context(
                            document_id=document_id,
                            question=question,
                            hits=hits,
                            counter=self._counter,
                            context_window_tokens=self._window,
                            reserved_output_tokens=self._reserve,
                        ),
                    )
                    selected, tokens = len(request.evidence), request.input_tokens
                except Exception:
                    pass
                else:
                    if not request.evidence:
                        return abstain()
                    raw = provider(
                        "generation",
                        lambda: self._llm.generate(
                            system=request.system, user=request.user
                        ),
                    )
                    try:
                        answer = timed(
                            "response_validation",
                            lambda: parse_response(
                                raw,
                                request=request,
                                document_id=document_id,
                                source=self._sources[document_id],
                                max_response_bytes=self._max_response,
                            ),
                        )
                    except ResponseValidationError:
                        pass
                    else:
                        outcome = (
                            Outcome.ANSWERED
                            if answer.state is AnswerState.ANSWERED
                            else Outcome.ABSTAINED
                        )
                        return PipelineResult(answer, telemetry(outcome))
                    raise InvalidModelOutput(telemetry(Outcome.INVALID_OUTPUT))
                raise InvalidApplicationInput(telemetry(Outcome.INVALID_INPUT))
            raise ProviderFailure(telemetry(Outcome.PROVIDER_FAILURE))
        raise InvalidApplicationInput(telemetry(Outcome.INVALID_INPUT))
