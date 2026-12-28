"""Offline synthetic demonstration. Embeddings AND generation are simulated."""

import json

from clauselens.chunking import chunk_document
from clauselens.llm import FakeLLM
from clauselens.pipeline import InvalidModelOutput, RAGPipeline
from clauselens.retrieval import InMemoryIndex


class SimulatedEmbedder:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class SyntheticCounter:
    def count_request(self, *, system: str, user: str) -> int:
        # Offline budget arithmetic only; not a generation model tokenizer.
        return len(system) + len(user) + 16


def main() -> None:
    source = "This agreement is governed by the laws of New York."
    foreign = "This unrelated agreement is governed by California law."
    chunks = chunk_document("demo", source, chunk_size=1000) + chunk_document(
        "other", foreign, chunk_size=1000
    )
    embedder = SimulatedEmbedder()
    index = InMemoryIndex(chunks, embedder.embed_documents([c.text for c in chunks]))
    citation = {"evidence_label": "E1", "start": 0, "end": len(source), "quote": source}
    response = {
        "document_id": "demo",
        "state": "answered",
        "text": "New York law governs.",
        "citations": [citation],
        "reason": None,
    }

    def pipeline(raw: str, empty: bool = False) -> RAGPipeline:
        return RAGPipeline(
            embedder=embedder,
            retriever=InMemoryIndex([], []) if empty else index,
            llm=FakeLLM(raw),
            counter=SyntheticCounter(),
            sources={"demo": source, "other": foreign},
            chunks=chunks,
            context_window_tokens=10000,
            reserved_output_tokens=500,
        )

    print(
        "SIMULATION: synthetic contracts, fake embeddings, fake LLM; not a model-quality evaluation."
    )
    result = pipeline(json.dumps(response)).run(
        document_id="demo", question="Which law governs?"
    )
    print(f"Valid answer: {result.answer.text}")
    c = result.answer.citations[0]
    print(f"Citation: demo [{c.start}, {c.end}) {c.quote!r}")
    missing = pipeline("must not be called", empty=True).run(
        document_id="demo", question="What is the insurance limit?"
    )
    print(f"No evidence: {missing.telemetry.outcome.value}; generation skipped")
    fabricated = {**response, "citations": [{**citation, "evidence_label": "E999"}]}
    for label, raw in [
        ("Fabricated citation", json.dumps(fabricated)),
        ("Malformed output", "not JSON"),
    ]:
        try:
            pipeline(raw).run(document_id="demo", question="Which law governs?")
        except InvalidModelOutput:
            print(f"{label}: rejected (invalid_model_output)")
        else:
            raise RuntimeError("demo expected validation rejection")
    assert all(
        c.evidence.hit.chunk.document_id == "demo" for c in result.answer.citations
    )
    assert result.telemetry.retrieved_chunks == 1
    print("Contract isolation: only demo evidence retrieved; other contract excluded")


if __name__ == "__main__":
    main()
