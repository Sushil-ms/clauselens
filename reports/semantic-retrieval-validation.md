# Initial in-memory semantic retrieval baseline

Model: `BAAI/bge-small-en-v1.5` at `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`.
Safetensors SHA-256: `3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad`.
Dataset SHA-256: `ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae`.
Source Git SHA: `a499e7b449683fabab3388340f11f73cc453d70e`; working tree dirty at benchmark start: `False`.
Environment: arm64, macOS-26.6.2-arm64-arm-64bit; selected device `mps`; float32, CLS pooling, L2 normalization, batch size 16.

## Configuration and partition

Original partition rules unchanged: 335 fit / 77 validation / 98 held-out. Only validation contracts are indexed/scored. The existing 512-total-token / 20% overlap baseline yields 1,973 chunks; overlap targets 102 original-document content-token indices. No fit or held-out annotations participate in this benchmark.
All 3,157 questions are embedded without query caching: 993 answerable and 2,164 unanswerable. There are 2,023 answer annotations. Each query searches only its own contract, never the full validation corpus.

## Relevance and denominators

- A retrieved chunk is relevant if it fully contains at least one gold answer span. Partial overlap or coverage by a union of chunks does not count.
- Recall@k: annotations recalled / annotations for each answerable question, then macro averaged over the 993 answerable questions. Duplicate annotations retain their weight.
- Micro annotation recall@k: recalled annotations / all 2,023 answer annotations. This differs from macro question recall.
- Hit@k: fraction of the 993 answerable questions with any recalled annotation.
- MRR: mean reciprocal first relevant rank in the full contract ranking over those same 993 questions; no-hit questions contribute zero. MRR@k instead assigns zero when the first relevant rank exceeds k.
- Empty-answer questions are counted and embedded, but excluded from every relevance denominator. They are not treated as successful abstentions. Zero-denominator metrics are JSON null.

| k | Recall@k (macro) | Hit@k | MRR@k | Annotation recall (micro) |
|---:|---:|---:|---:|---:|
| 1 | 18.65% | 22.86% | 0.2286 | 15.62% |
| 3 | 38.63% | 44.41% | 0.3206 | 33.27% |
| 5 | 52.22% | 58.41% | 0.3525 | 44.74% |
| 10 | 70.38% | 75.83% | 0.3759 | 64.56% |

Full-ranking MRR: **0.3880**. Full-ranking annotation recall: **97.48%**, exactly matching the previous token-containment ceiling. Full-ranking Hit: 98.69%. The 13 answerable questions with no fully containing chunk remain misses in all denominators.

## Actual local timing

| Workload | Items | Total embedding seconds | Items/s | Amortized ms/item | Batch p50 ms | Batch p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| Document chunks | 1,973 | 44.757 | 44.08 | 22.685 | 357.201 | 381.444 |
| Queries (including unanswerable) | 3,157 | 7.588 | 416.03 | 2.404 | 34.212 | 46.507 |

Model load/verification: 10.900s; two single-input warmups: 0.129s; chunk construction: 2.942s; index construction and all contract rankings: 1.566s; total benchmark: 68.211s.
Actual maximum inputs: 512 document tokens and 113 query tokens (including specials/instruction). **Zero token-limit violations**; overlong inputs raise rather than truncate.

Timing includes tokenizer preparation, synchronized device execution, transfers to CPU, and normalization; load and warmup are separate. Batch latency excludes request-wide tokenization. Amortized ms/item is not individual-query latency; the final batch can be smaller. The warmup is short, so first full-size-batch effects may remain. These are single-run local CPU/MPS observations, not a production SLA. CPU additionally passed a real batched document/query smoke test; a full CPU benchmark was not run.

## Normalization correction

Finite, nonzero vectors are scaled by their largest absolute component before computing the L2 norm. This prevents subnormal rounding from producing non-unit vectors and avoids norm overflow for very large finite inputs. Zero vectors (including signed zero) and NaN/Inf inputs remain rejected. Regression tests cover scale invariance, the smallest subnormal vectors, and cosine ranking stability for subnormal document/query vectors. All reviewed retrieval metrics remain unchanged.

## Architecture and verification

- Optional embeddings dependencies: torch 2.9.1, transformers 4.57.3, safetensors 0.7.0, numpy 2.3.5. The default dev-only CI needs none of these; tests use deterministic mock inference, vectors, and runtime modules.
- Local, revision-pinned safetensors and four tokenizer/config files are SHA-256 checked. Query instructions apply only to queries; exact source text and chunk metadata survive unchanged. Model inference uses eval/inference mode with no remote code or implicit downloads.
- InMemoryIndex performs exact cosine ranking scoped by required document ID; exact ties sort by immutable chunk ID. No vector database, reranking, fine-tuning, or generation is introduced.
- ./scripts/verify.sh --cuad passed formatting/lint, 170 pytest tests (122 existing + 48 retrieval tests), and all six CUAD checks in the dev-only environment, with inference dependencies uninstalled.
- Post-fix validation and clean-source MPS runs reproduced every reviewed Recall/Hit/MRR metric exactly. The final source/data fingerprints were checked after execution; source or dataset changes during a benchmark fail it.

## Limitations and next step

- A general pretrained embedding model and original CUAD question templates are an initial baseline, not a domain-tuned retriever. Many questions share category templates; observations are correlated. No-answer performance and abstention need a separate evaluation.
- Overlapping chunks can produce redundant top-k hits. Full containment is a strict proxy for usefulness: partial but useful passages get no credit, and fully containing irrelevant context may still reduce downstream answer quality.
- Ranking is deterministic for fixed vectors and exact ties. Floating-point differences across hardware/library versions can change near-tied scores. MPS availability is checked; runtime failures are propagated rather than silently retried on CPU. No cross-device bitwise equivalence is claimed.
- Exact search stores vectors and ranks in memory; this deliberately does not address large-corpus scaling, persistence, concurrent serving, or index/model version migration. Never mix vectors from incompatible model/tokenizer configurations.
- The benchmark was generated from the clean source commit identified above; working_tree_dirty=false records the state before report output. Implementation/tests and these reports are separate commits. Source fingerprints match the committed implementation/dependency files. They do not cover tests, docs, the full environment, or ignored artifacts beyond the explicit model hash manifest. Reports contain no contract text, query text, answer text, titles, or embedding vectors.
- Next, compare a fixed query formulation or lexical retrieval baseline on this same validation partition, reporting Recall/Hit/MRR and redundancy before adding storage infrastructure. Keep the held-out partition untouched.

[Machine-readable report](semantic-retrieval-validation.json). Model behavior follows the [BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5).
