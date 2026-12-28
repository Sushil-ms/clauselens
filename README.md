# ClauseLens

A learning and portfolio project for a contract-review assistant that answers
questions about commercial contracts and cites the exact supporting clause.
Answers are intended to be evaluated against lawyer-labelled CUAD annotations.
This is not legal advice.

Currently implemented: CUAD loading, clause category extraction, a deterministic
contract-level train/test split, offset-preserving fixed-size chunking, and dataset
integrity checks, local BGE embeddings, and contract-scoped in-memory semantic
retrieval, and citation-validated RAG orchestration with a simulated offline demo.
A real generation provider is not integrated.

## RAG architecture and public interfaces

```mermaid
flowchart TD
    A[Authorized contract ID and question] --> B[Input and request-budget preflight]
    B --> C[Injected query Embedder]
    C --> D[Contract-scoped Retriever / InMemoryIndex]
    E[Original sources and chunk manifest] --> F[Scope and source validation]
    D --> F
    F --> G[Whole-chunk context assembly and request token counter]
    G --> H{Usable evidence?}
    H -->|No| I[Insufficient-evidence Answer]
    H -->|Yes| J[Trusted system instructions + untrusted JSON user data]
    J --> K[Injected LLM; built-in demo uses FakeLLM]
    K --> L[Strict JSON and citation/source validation]
    L --> M[Answer or sanitized failure]
    B -.-> N[Separate content-free telemetry]
    L -.-> N
```

| Interface | Responsibility |
|---|---|
| `Evidence`, `Citation`, `Answer` | Frozen validated domain values; exact character spans and explicit answer/abstention states |
| `Embedder` | Document/query vectors from the same model configuration |
| `Retriever.search` | Ranked, contract-scoped hits; `InMemoryIndex` provides cosine ranking with ID tie-breaking |
| `RequestTokenCounter.count_request` | Actual generation-model tokenizer plus complete message framing |
| `assemble_context` / `GroundedRequest` | Deduplicated whole chunks, deterministic labels, exact JSON, final request-budget check |
| `LLM.generate` | Explicitly injected generation; `FakeLLM` is deterministic and offline |
| `parse_response` | Strict schema/type checks and atomic validation against selected evidence and original source |
| `RAGPipeline.run` | Input preflight, query embedding, retrieval, selection, generation, validation, and short-circuits |
| `RunTelemetry` / `PipelineResult` | Frozen tuples, nonnegative durations/counts and outcome consistency; no content fields |

Fresh reproducible setup and offline verification (Python 3.12, uv):

```sh
uv sync --locked --extra dev
uv run --locked --extra dev python scripts/demo_rag.py
./scripts/verify.sh
./scripts/verify.sh --cuad
```

The final command requires the separately supplied, ignored CUAD dataset. CI uses
synthetic fixtures and does not download models or require a generation provider.

A valid abstention is an Answer, not an error. Standalone invalid response data
raises `ResponseValidationError`. Pipeline calls distinguish
`InvalidApplicationInput`, `ProviderFailure`, and `InvalidModelOutput`; each carries
aggregate telemetry. Invalid construction/configuration raises `ValueError`.
Exceptions from injected providers are sanitized without retrying or converting
them to insufficient evidence. Invalid clock durations fail instead of inventing
zero measurements. Timing measures completed/failed query stages, not prior index
preparation or end-user network latency.

Security boundaries: application callers must authorize each contract ID before
calling the pipeline. Contract scoping is isolation, not an authentication system.
Injected providers/counters/retrievers are trusted application code, not sandboxed
plugins. Only the built-in offline demo guarantees no transmission; approving a
remote provider means explicitly approving its data flow. Do not log Answer,
Evidence, source manifests, provider exceptions, or captured traceback locals.
Default telemetry/public failures contain no questions, source text, raw responses,
embeddings, or document IDs. Counts and timing may still be sensitive metadata.
Python frozen values prevent ordinary mutation, not deliberate reflective tampering.

Compatibility boundary: the manifest checks source text, offsets and contract IDs,
not vector/model identity. `InMemoryIndex` rejects dimension mismatches, but vectors
from different same-dimensional models cannot be detected by these protocols.
Build index/query embeddings with the same pinned model and tokenizer. A real
provider integration needs an explicit compatibility manifest, matching request
counter/chat template and enforced output limit, deadlines, and an approved data
policy. Those integrations are future work, not implemented or evaluated here.

Decision record: [provider-independent orchestration](docs/decisions/0001-provider-independent-rag.md).

## Grounded request assembly

The RAG models, prompt builder, strict response parser, and injected orchestration
are available. The existing retrieval interface is
unchanged. `assemble_context` in `clauselens.context` accepts ranked `SearchHit`
values, a contract ID, question, context-window limit, reserved output tokens,
and an injected `RequestTokenCounter`.

The counter must implement `count_request(system=..., user=...)` using the actual
generation model tokenizer and its complete message template, including special
tokens, role framing and assistant-generation prefix. BGE token counts are not
used for this budget. Test counters are synthetic and do not measure real model
capacity. A future provider adapter must send these exact system/user messages,
use the same framing as its counter, and enforce the reserved maximum output.

Selection validates all hits first, including those that would exceed the budget.
Cross-contract hits and repeated chunk IDs with different text, coordinates,
metadata or scores fail explicitly. Identical repeats retain their first position.
Remaining hits keep their supplied retrieval ranking. Each whole chunk is tried
in order; oversized chunks are skipped and later smaller chunks may fit. Labels
E1, E2, ... are assigned consecutively to admitted chunks. No chunk is trimmed,
normalized, merged, or decoded. Distinct overlapping chunks are retained.

Each candidate request is serialized as deterministic JSON and counted together
with the fixed system instructions and response schema. A final recount verifies
input tokens plus reserved output tokens fit the context window. Invalid budgets
or counters fail explicitly. Instructions/questions that cannot fit raise
`ContextBudgetError`. An empty selection is a valid request whose instructions
require insufficient-evidence abstention; it is not a model-generated Answer yet.

The greedy policy preserves relative rank, but does not maximize total evidence
or guarantee that the most useful combination fits. Recounting whole requests
costs more than adding isolated chunk counts, but accounts for token-boundary and
serialization effects. Counters must be deterministic and accurate for the chosen
provider; this interface cannot establish those properties by itself.

Trusted system instructions contain the expected JSON response schema. Question
and exact contract text appear only as untrusted JSON data in the user message.
Instructions require exact quoted citations with absolute half-open character
offsets and forbid fabricated evidence. JSON escaping prevents data from breaking
the JSON structure; it does not guarantee that a model resists prompt injection.
Later response validation must check selected-evidence membership, source slices,
and answer consistency. Semantic support is not proved by a valid citation.
No provider is selected, no request is transmitted, and no model is downloaded.

## Structured response validation

`parse_response` in `clauselens.responses` accepts raw response text, the assembled
`GroundedRequest`, the application-selected document ID, and original source text.
It returns the existing immutable `Answer` only after all required citations pass.
Valid insufficient-evidence abstention is an `AnswerState.ABSTAINED` result;
malformed output raises `ResponseValidationError` and is never converted to
ordinary abstention. No malformed output is repaired or searched for a JSON block.

JSON decoding rejects duplicate keys at every level, unknown/missing fields,
nonfinite numbers, invalid Unicode, trailing content, and incorrect types (including
boolean or floating-point citation offsets). Responses default to a 65,536 UTF-8
byte limit, configurable up to 1 MiB; nesting is limited to 32 levels. These bounds
are independent of the model output-token reservation. Requests have a separate
1 MiB serialized-payload bound and validate immutable evidence, unique identities,
contract isolation, canonical payload correspondence, and token-accounting values.
Actual token counts still depend on the injected generation counter.

Only evidence retained in the assembled request is citable. Labels resolve to the
original immutable Evidence/SearchHit/Chunk objects. Model-supplied document IDs
must equal application state; chunk IDs or other citation metadata are forbidden.
All selected chunk text must match the original document at its stored coordinates.
Every citation must use absolute, nonempty, half-open character offsets within its
chunk and an exact quote matching both chunk and source. Repeated text is resolved
solely by the supplied offsets; there is no first-match search or normalization.
Any failed citation rejects the entire response before a result can escape.

Errors use fixed diagnostic messages without source text, response fragments,
unknown keys, or model identifiers. Decoder exceptions retaining raw text are not
chained into public failures, and the parser does not log responses or contracts.

The current schema contains one answer-text field and a response-level citation
list. Answers without citations are rejected. Exact citation provenance does not
establish semantic entailment or factual correctness, and cannot prove that every
claim inside a multi-claim answer is supported. Claim-level semantic verification
requires a separate design; this parser does not infer it from punctuation or a
valid quote. Prompt instructions and structural validation do not guarantee model
resistance to prompt injection. No provider calls or dataset tuning are added.

## End-to-end RAG pipeline and offline demonstration

`RAGPipeline` composes the existing `Embedder`, a structural `Retriever` interface
(implemented by `InMemoryIndex`), `RequestTokenCounter`, `LLM`, context assembly,
and strict response validation. Supply a prebuilt index, its chunk manifest, and
original source strings. Build document embeddings once with the same embedder
used for queries; mixing model versions is invalid. Index construction remains
explicit so callers can reuse an index across questions. Per-query telemetry
covers query embedding and search, not prior index preparation.

The pipeline snapshots source/manifest state and verifies every chunk against the
original source at construction. It validates contract identity, question, k and
question/instruction budget before query inference. An empty contract manifest
short-circuits before embedding; empty search results or no chunks fitting the
budget short-circuit before generation. Retrieval results must match the registered
manifest and contract. The supplied ranking remains unchanged. Every generated
response passes strict citation/source validation before an Answer is returned.

`PipelineResult` separates `Answer` from immutable `RunTelemetry`. Telemetry records
monotonic stage durations, retrieved/selected chunk counts, request input tokens,
reserved output tokens, and outcome. `InvalidApplicationInput`, `InvalidModelOutput`,
and `ProviderFailure` carry only sanitized status and telemetry. A legitimate
insufficient-evidence abstention is a successful domain result. No automatic
retries, provider switching, logging, or remote calls are introduced. Providers
must enforce their configured output maximum to match the pipeline reservation;
the current LLM protocol carries system/user strings, not provider decoding options.

Run the reproducible synthetic demonstration without optional inference packages,
model weights, API keys or downloads:

```sh
uv run --locked --extra dev python scripts/demo_rag.py
uv run --locked --extra dev pytest tests/test_pipeline.py
./scripts/verify.sh --cuad
```

The demo explicitly simulates BOTH embeddings and generation, using the existing
`FakeLLM` and `InMemoryIndex`. It demonstrates an exactly cited answer, no-evidence
abstention without generation, fabricated-citation rejection, malformed-output
rejection, and exclusion of another contract. These are integration demonstrations,
not embedding/generation quality measurements or CUAD answer-quality benchmarks.
Only the demo prints synthetic answer/quote text; the library does not log content.
Applications must avoid logging domain objects or tracebacks with captured locals,
which can contain confidential data even though public error messages are redacted.

For the next provider integration, prefer an explicitly configured local model
adapter with revision-pinned artifacts and a matching tokenizer/chat-template
counter. It keeps contracts on the machine but requires separate runtime/weight
installation, sufficient RAM/accelerator capacity, and real quality/latency testing.
An explicitly approved hosted API adapter can reduce local hardware requirements
but introduces per-call costs, network dependency, and transmission/retention
considerations. Both require matching output limits, deadlines and provider-specific
error handling without silent retries. Neither provider is installed, downloaded,
or called by this milestone; hosted contract transmission requires approval.

Limitations remain: citation provenance does not prove semantic entailment; model
abstention quality is unmeasured; prompt injection is not eliminated; greedy context
packing may omit useful evidence. An injected retriever is responsible for ranking
determinism, and an injected counter must match the generation model. Existing
retrieval benchmarks and dataset split definitions remain unchanged.

## Local semantic retrieval

Install the optional inference dependencies and explicitly download the pinned
tokenizer/config files plus safetensors weights (about 133 MB):

```sh
uv sync --locked --extra dev --extra embeddings
uv run --locked --extra embeddings python scripts/download_tokenizer.py --with-weights
uv run --locked --extra embeddings python scripts/benchmark_retrieval.py \
  --model-directory data/tokenizers/bge-small-en-v1.5 \
  --device auto --batch-size 16 --output reports/semantic-retrieval-validation.json
```

`embeddings` pins PyTorch 2.9.1, Transformers 4.57.3, safetensors 0.7.0, and NumPy
2.3.5. The default dev environment and CI do not install this extra. Tests inject
deterministic inference functions and mock the runtime; no model downloads occur
during tests. `verify.sh` syncs only the dev extra; use `--extra embeddings` on
subsequent inference commands to restore that optional environment.

The local runtime verifies weights SHA-256
`3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad`
and the existing tokenizer/config fingerprints at BGE revision
`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`. It loads local safetensors only,
disables remote model code, and runs float32 inference in eval/inference mode.
`--device auto` selects available Apple Silicon MPS, otherwise CPU. Explicit MPS
fails when unavailable; runtime errors are propagated rather than silently moving
inference to CPU. Use `--device cpu` explicitly when needed. No embeddings or user
contract text are sent to a remote service.

`BGEEmbedder` provides batched `embed_documents` and `embed_queries`. The query
instruction is `Represent this sentence for searching relevant passages: `;
documents have no prefix. All inputs include the model's CLS/SEP tokens and must
fit 512 total tokens, including the query instruction. A whole request is checked
before inference; truncation and padding are disabled in the tokenizer, and only
batch padding is added by the runtime. Empty lists return no vectors; blank text
is rejected. Original text is not stripped or rewritten. CLS pooling produces
384-dimensional vectors, followed by L2 normalization. These choices follow the
[BGE model instructions](https://huggingface.co/BAAI/bge-small-en-v1.5).

`InMemoryIndex(chunks, vectors).search(query_vector, document_id=..., k=...)`
returns immutable `SearchHit` objects containing the original `Chunk` and cosine
score. The contract ID is mandatory. Scores sort descending, then exact ties by
chunk ID ascending. Zero/nonfinite vectors, duplicate IDs, invalid k, and dimension
mismatches fail explicitly. Chunk IDs, text, and character offsets are unchanged.
This is deterministic exact ranking for fixed vectors; CPU/MPS/library floating
point differences can affect close scores. Similarity scores are not probabilities.

The benchmark uses the existing 77 validation contracts only, with the established
512-token / 20% overlap configuration, no query caching, and k = 1, 3, 5, 10.
Override `--ks`, `--token-budget`, or `--overlap-percent` explicitly; never select
them against held-out contracts. All query embeddings include unanswerable
questions so timing reflects the entire query workload.

Relevance means one chunk fully contains an annotated answer span; partial or
multi-chunk union coverage does not count. For each answerable question,
Recall@k is recalled annotations / its annotations, then averaged equally across
answerable questions. Hit@k is the fraction of answerable questions with at least
one recalled annotation. MRR is mean reciprocal first relevant rank over the
full contract ranking; MRR@k counts ranks beyond k as zero. Misses, including
answers no chunk fully contains, remain in denominators. Duplicate annotations
retain their weight. Micro annotation recall is also reported separately.
Empty-answer questions are counted but excluded from all relevance denominators;
zero denominators produce JSON null. There is no learned abstention or generation.

Reports include dataset/model/source fingerprints, Git SHA and dirty status at
run start, device/library configuration, aggregate metrics, and actual batched
embedding timing. Source/data changes during a run cause failure. Timings exclude
model load and warmup (reported separately), include tokenization/transfers/L2
normalization, and synchronize MPS. Batch p50/p95 and amortized seconds/item are
different from individual-query latency; first full-size batch startup effects may
remain. Raw contract text, questions, answers, embeddings, and contract titles are
not recorded. See [measured results and limitations](reports/semantic-retrieval-validation.md).

## Document chunking

```python
from clauselens.chunking import chunk_document

chunks = chunk_document("contract-123", original_text, chunk_size=1000, overlap=200)
assert all(c.text == original_text[c.start:c.end] for c in chunks)
```

Sizes and zero-based offsets count Python string characters; `end` is exclusive.
The example parameters are illustrative, not tuned recommendations. Chunking uses
only the document ID and source text, never questions, categories, or gold answers.
The immutable typed `Chunk` stores `chunk_id`, `document_id`, `start`, `end`, and
`text`. No whitespace normalization, trimming, padding, or newline conversion occurs.

Chunks advance by `chunk_size - overlap`; the final chunk may be shorter, and
processing stops when a chunk reaches the source end. Empty text returns no chunks.
Size must be a positive integer and overlap an integer in `[0, chunk_size)`;
booleans are rejected. A nonempty string document ID and string text are required.

IDs use SHA-256 over a versioned JSON tuple containing the document ID, a SHA-256
of the full UTF-8 source, and the start/end offsets. Identical inputs reproduce IDs
across runs; source edits invalidate IDs even for unchanged slices. The same source
span has the same ID across configurations. Callers must supply stable document IDs.

Limitations: boundaries may cut words, clauses, or Unicode grapheme sequences.
Character sizes do not enforce model token limits. Results are materialized in
memory and overlap duplicates text. This milestone adds no retrieval, tokenization,
clause-aware boundaries, or annotation-based chunk selection. Offsets refer to the
exact supplied Python string, not original file bytes or PDF coordinates.

## Chunking benchmark

### Model-aware token chunks

The token path uses `tokenizers==0.22.1` without Transformers, PyTorch, LangChain,
model weights, or a vector database. It is CPU-based and runs on Apple Silicon.
The chosen tokenizer is compatible with
[BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), a local
English embedding candidate with a 512-token input limit. MiniLM-L6-v2 was also
considered, but its standard sentence-transformer configuration limits inputs to
256 tokens; tiktoken is not the tokenizer for these BERT-family models. A full
Transformers dependency is unnecessary for this milestone.

Explicitly obtain only the revision-pinned tokenizer and three configuration files:

```sh
uv run --locked python scripts/download_tokenizer.py
uv run --locked --extra dev python scripts/benchmark_chunking.py --mode tokens \
  --tokenizer-directory data/tokenizers/bge-small-en-v1.5 \
  --output reports/token-chunking-validation.json
```

No downloads occur during chunking, benchmarking, or standard CI. The ignored
artifact directory can be copied from another machine. The loader checks all
four SHA-256 fingerprints against revision
`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`. Its model config, tokenizer config,
and sentence-transformer config agree on 512 positions/input tokens.

`OffsetTokenizer` exposes content-token character offsets, total input count,
special-token overhead, and maximum input length. `LocalTokenizer` wraps a cloned
HF tokenizer with truncation and padding disabled. `chunk_document_tokens` keeps
the immutable `Chunk` model and existing v1 source/span identifier format; the
character chunker is unchanged. Neither chunker reads annotations.

Token budgets 128/256/512 include `[CLS]` and `[SEP]`, leaving 126/254/510 content
tokens. Overlap percentages use floor(content capacity × percent / 100).
Source slices retain leading/trailing whitespace and token-ignored characters;
inter-token gaps attach to the preceding window. A nonempty token-free document
produces one exact chunk; an empty document produces none. Token offsets must be
ordered Python character intervals, not byte offsets. Positive source overlaps
are grouped transitively into indivisible boundary groups. A normalized Hangul
syllable can produce two or three tokens with the same offset: group cost is the
number of original tokens, not one token per group. Touching spans stay separate.

Each candidate slice is re-tokenized: a WordPiece continuation can expand when
isolated from its prefix. Windows shrink until their actual input counts fit.
Requested overlap targets original-document token indices, not independently
re-tokenized shared text. A target inside an indivisible group rounds toward its
beginning; a strict advance to the next group guarantees progress. Realized
original-index overlap may therefore be higher or lower than requested. The
shared text can tokenize differently on its own and has no requested-overlap
upper bound. If even one indivisible group cannot fit after re-tokenization,
chunking raises an explicit error. No silent truncation occurs.
The adapter normalizes internally for counting but source text is never decoded,
normalized, or rewritten. Character/grapheme boundaries are not guaranteed.
Unknown tokens can hide lexical detail despite a low token count. Other tokenizer
families with out-of-order or byte offsets need a separate adapter/strategy.

To audit the existing character baseline against the same model limit:

```sh
uv run --locked --extra dev python scripts/benchmark_chunking.py \
  --sizes 4000 --overlap-percent 20 \
  --tokenizer-directory data/tokenizers/bge-small-en-v1.5 \
  --output reports/character-baseline-token-audit.json
```

Schema v3 includes model/revision/artifact hashes, tokenizer library version, tokenizer
load time, total token-length statistics (including specials), and violation counts.
The inherited `chunk_sizes` field is interpreted by `configuration.mode`; token
results also record `token_budget` and `requested_overlap_original_tokens`.
`measured_overlap_statistics` separately summarizes adjacent shared slices in
characters, original-document tokens, and re-tokenized content tokens (special
tokens excluded), with min/mean/p50/p95/max and counts above/below the request.
Each original token intersecting a shared slice is counted, including repeated
source offsets; character cuts may intersect only part of an original token.
Character violations use
the model limit; token violations use the requested budget. Timed runs include
chunk construction, recounting, and span evaluation; tokenizer loading is timed
separately. Token chunk results are coverage measurements, not embedding quality.
Passage chunks use no query instruction; any future passage prefix must be budgeted
and re-counted. Unit tests use an offline WordPiece fixture, not downloaded models.
See [token benchmark results](reports/token-chunking-validation.md).

### Character chunks

```sh
uv run --locked --extra dev python scripts/benchmark_chunking.py \
  --output reports/chunking-validation.json
```

Defaults compare character sizes 500, 1000, 2000, 4000 and overlap percentages
0, 10, 20. Override with `--sizes 1000 2000 --overlap-percent 10 20`,
`--dataset path/to/CUADv1.json`, or `--validation-percent 20`. Percentages become
integer character overlaps using floor division. Run from the repository root.

The original `split_by_contract` is applied first. Only its training contracts
are eligible for validation: SHA-256 of `clauselens-validation-v1` followed by
a NUL character and the exact title, interpreted as an integer modulo 100, must
be below the validation percentage. Remaining training contracts form the fit
partition. Never use the held-out partition for selecting these parameters.

Metrics count each nonempty answer annotation once, including repeated spans:
full containment means an entire answer lies in one chunk; partial-only means
some positive intersection but no full containment; uncovered means no positive
intersection. These three counts partition the answer spans. Not-fully-contained
counts both partial-only and uncovered spans. Best overlap is the maximum
single-chunk intersection length divided by answer length. Rates are micro
averages over annotations, not averages of document/category scores; no-answer
questions are excluded. Empty denominators are JSON null. Invalid validation
annotations fail the benchmark rather than silently disappearing.

Reports contain dataset byte SHA-256, configuration, partition counts and title
list fingerprint, Git SHA, dirty status (including untracked files), relevant
source/dependency-file fingerprints, Python version, UTC timestamp, per-config
and total elapsed seconds, measured metrics, and chunk statistics. Percentiles
use nearest rank. Reports contain no contract text, answer text, or titles.
Deterministic inputs reproduce metrics; timestamps and timings naturally vary.
Dirty status and file hashes identify uncommitted implementations; preserve the
matching source files to reproduce them. See `reports/chunking-validation.md`
for the initial comparison and limitations.

## Setup

Install uv and ensure Python 3.12 is available. From the repository root:

```sh
uv sync --locked --extra dev
```

This installs the package and pinned development dependencies into `.venv`.
`.python-version` selects Python 3.12; `uv.lock` records resolved dependencies.

## Dataset

Place the CUAD v1 SQuAD-format dataset at `data/CUADv1.json`. The `data/` directory
is gitignored; never commit datasets or confidential user contracts.
Do not use CUAD's supplied `train_separate_questions.json` or `test.json` splits.

Preserve original contract whitespace because answer spans use character offsets.
Use the existing title-hash contract split and never train, tune, or select
hyperparameters on the test partition. See `CLAUDE.md` for the exact rules.

## Validation

Run from the repository root after setup:

```sh
./scripts/verify.sh
```

This syncs locked development dependencies, checks Ruff formatting and linting,
and runs all unit tests, including verification regression tests using synthetic
data. It does not require CUAD. GitHub Actions runs this same command on pushes
and pull requests using Python 3.12 and uv 0.11.1.

Optionally include all six checks against the local CUAD dataset:

```sh
./scripts/verify.sh --cuad
./scripts/verify.sh --cuad /path/to/CUADv1.json
```

The exploration script now exits successfully only when all six checks pass.
Missing files, failed checks, unfinished checks, and skipped checks produce a
nonzero exit status. You can also run it directly:

```sh
uv run --locked --extra dev python scripts/explore_cuad.py data/CUADv1.json
```

To apply formatting or run individual checks:

```sh
uv run --locked --extra dev ruff format src scripts tests
uv run --locked --extra dev ruff check src scripts tests
uv run --locked --extra dev pytest
```

Ruff is pinned in the development extra. Checks cover project Python code and
exclude the local dataset and upstream CUAD reference checkout.

## Development guidance

Read `CLAUDE.md` for engineering instructions and implementation ownership. `AGENTS.md` directs Codex to the same guidance. Codex implements complete production code, including core algorithms, infrastructure,
and tests. Learning and interview preparation happen separately in ChatGPT.
