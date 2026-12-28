# Provider-independent RAG orchestration

Status: proposed for review with the RAG pull request.

## Context

The existing pinned BGE retrieval baseline supplies exact source spans. Adding
answer generation must preserve contract isolation and provenance while allowing
local or explicitly approved hosted providers. Offline CI cannot require paid
APIs, model weights, or confidential datasets.

## Decision

Compose structural Embedder, Retriever, RequestTokenCounter and LLM interfaces.
Keep index preparation explicit and sources/chunks snapshotted. Validate requests
before query inference and reject manifest/scope inconsistencies before generation.
Preserve supplied ranking; deduplicate identical chunk IDs, reject conflicts, and
pack whole chunks greedily without source rewriting. Recount complete serialized
requests with reserved output capacity using the generation provider's counter.

Use immutable domain/request/telemetry values and a strict response-level JSON
schema. Only selected evidence labels can resolve to trusted Chunk/SearchHit
objects. Every citation must match its absolute half-open source coordinates in
both the chunk and original document. Validation is atomic, and failures are not
ordinary abstentions. Never repair model output or search for a convenient quote.

Keep provider errors sanitized and telemetry separate from domain data. No silent
retries, provider switching, default logging, or implicit downloads. Demonstrate
integration with simulated embeddings, a fake LLM and synthetic contracts only.

## Consequences and alternatives

Direct provider calls inside retrieval would couple privacy and inference policy
to indexing; dependency injection keeps those choices explicit and testable.
Framework integration and a vector database add no required capability for this
milestone and are omitted. Greedy packing favors ranking order over maximum
coverage and recounts full requests for correctness rather than adding token costs.

A matching embedding/index model is an application assumption; equal dimensions
alone do not prove compatibility. The counter is trusted to implement the actual
generation model's message framing. The LLM adapter must enforce its configured
output reservation. Real-model adapters, compatibility metadata, deadlines,
authorization, retention policy and quality evaluation require separate review.

Exact citation provenance does not prove semantic entailment, factual correctness,
or support for every claim in free-form text. JSON isolation/instructions cannot
guarantee prompt-injection resistance. No generation accuracy is claimed. Existing
retrieval metrics, dataset partitions and benchmark definitions are preserved.
