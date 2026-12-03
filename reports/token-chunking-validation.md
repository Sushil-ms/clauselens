# Token-aware chunking validation — review fixes

Model: `BAAI/bge-small-en-v1.5`; tokenizer runtime `0.22.1`.
Model revision: `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`; four artifact hashes are recorded in JSON.
Dataset SHA-256: `ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae`.
Git SHA: `09d054277a8a00768a05bd0ed5289c43161b5a5b`; working tree dirty: `False`.
Counts remain 335 fit / 77 validation / 98 held-out. Only 2,023 validation answer annotations are scored. No held-out tuning.

| Budget | Requested overlap | Contained | Partial only | Chunks | Mean tokens | p50 / p95 / max | Violations | Seconds |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 10% (12) | 68.41% | 31.59% | 7,014 | 127.4 | 128 / 128 / 128 | 0 | 8.521 |
| 128 | 20% (25) | 71.97% | 28.03% | 7,901 | 127.5 | 128 / 128 / 128 | 0 | 9.039 |
| 256 | 10% (25) | 85.81% | 14.19% | 3,507 | 253.5 | 256 / 256 / 256 | 0 | 7.037 |
| 256 | 20% (50) | 90.95% | 9.05% | 3,924 | 254.0 | 256 / 256 / 256 | 0 | 7.044 |
| 512 | 10% (51) | 95.30% | 4.70% | 1,761 | 503.0 | 512 / 512 / 512 | 0 | 5.129 |
| 512 | 20% (102) | 97.48% | 2.52% | 1,973 | 503.6 | 512 / 512 / 512 | 0 | 5.583 |

## Requested versus measured overlap

The request targets original-document content-token indices: floor((total budget - 2 specials) × percentage / 100). Each normalized token counts, even when several tokens share the same source character. Group-boundary rounding and strict forward progress can move the realized original-index overlap above or below the request. Independently re-tokenized shared text is a different measurement with no requested-overlap upper bound.

| Budget / percentage | Requested original tokens | Pairs | Original min–max | Shared-text tokens min / mean / max | Shared-text pairs above request |
|---:|---:|---:|---:|---:|---:|
| 128 / 10% | 12 | 6,937 | 12–12 | 10 / 12.0071 / 14 | 76 |
| 128 / 20% | 25 | 7,824 | 25–25 | 22 / 25.0049 / 27 | 77 |
| 256 / 10% | 25 | 3,430 | 25–25 | 23 / 25.0111 / 27 | 60 |
| 256 / 20% | 50 | 3,847 | 50–50 | 48 / 50.0068 / 51 | 52 |
| 512 / 10% | 51 | 1,684 | 51–51 | 49 / 51.0089 / 52 | 26 |
| 512 / 20% | 102 | 1,896 | 102–102 | 100 / 102.0053 / 103 | 23 |

JSON also records overlap character distributions, p50/p95, and counts of original-token overlaps above/below requests. Specials are excluded from shared-text content counts but included in every chunk budget check. For character-cut audits, original-token overlap counts every token with positive intersection, including partially cut tokens.

## Unicode boundary correction

Pinned BGE maps 가 to two tokens with offsets [(0,1), (0,1)] and 각 to three tokens with those offsets. These valid mappings previously raised an error. Positive-overlap source intervals now form transitive, indivisible boundary groups. Touching intervals remain separate. Window proposals retain each group's original token cost; each candidate source slice is re-tokenized and shrunk only at group boundaries until its full input count fits. An indivisible group that still cannot fit raises an explicit ValueError. Strictly increasing group starts prevent stalling and ensure complete character coverage on success; no group is dropped or split.

Offline fixtures reproduce precomposed Hangul and decomposed Jamo offsets/costs, transitive overlaps, unfit groups, and source coverage with whitespace. A WordPiece continuation fixture requests one original-token overlap but its independently re-tokenized shared text costs three. A group-rounding fixture realizes two original-token overlaps for a request of one. An additional local smoke test using the actual pinned tokenizer passed 35 Hangul/Jamo document/budget combinations.

## Baseline comparison and recommendation

The original 4,000-character / 20% overlap baseline retains 99.31% containment and 0.69% partial-only coverage, with 1,220 chunks. BGE token mean 810.9, p50 814, p95 996, max 2101. **1,174/1,220 exceed 512 tokens**. Audit time 2.864s.

Recommend **512 total tokens / 20% requested overlap (102 original content-token indices)** as the model-compatible coverage baseline: 1,972/2,023 fully contained (97.48%), 51 partial-only (2.52%), zero violations. The 256/20% configuration remains a smaller-context comparator. These are coverage results, not embedding or retrieval quality claims.

All six token configurations reproduce their previous metrics, chunk counts, and token-length statistics exactly. All 12 character configurations were rerun and match the historical report's metrics and chunk statistics. The character chunker, Chunk model, v1 IDs, and partition rules are unchanged. The old character report remains a historical run rather than having its provenance rewritten.

## Timing, provenance, and limitations

Token benchmark elapsed 42.549s plus tokenizer load 0.031s. Timings now include measured-overlap instrumentation (source-offset encoding, shared-slice recounting, and overlap scans), as well as construction and evaluation; they are not directly comparable to earlier timings lacking that instrumentation. These are single local CPU runs, not model inference measurements.

- Schema v3 separates requested_overlap_original_tokens from measured_overlap_statistics; the ambiguous v2 overlap_tokens field is replaced. Source and tokenizer artifact hashes were verified against the actual files used. No raw contract or answer text is recorded.
- Git SHA identifies the clean implementation commit used for this run; dirty=false was verified before outputs were copied into the repository. Reports are saved in a separate subsequent commit, so its SHA necessarily differs from the measured source commit. Source hashes cover the listed implementation/dependency files, not the whole working tree. Tests, docs, interpreter binaries, runtime environment, and unrelated/ignored files are not reconstructed by these hashes. Preserve the referenced source commit and dataset bytes together with reports. Timestamps and timings vary.
- Source whitespace and character offsets remain exact. Normalization affects tokenization only. Groups protect overlapping source spans, not all linguistic words or Unicode grapheme clusters. Out-of-order or byte offsets require a separate strategy.
- Budget checks reserve two BGE specials and use untruncated re-encoding. Any future passage prefix needs separate budget accounting. Unknown tokens and normalization can conceal lexical detail despite satisfying the budget.
- Zero uncovered spans follow from complete source coverage; not-fully-contained counts expose boundary-spanning/oversized answers. Micro averages weight repeated annotations; no-answer questions are excluded. No semantic retrieval/model-quality experiment or vector database is included.

Sources: [BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5), [pinned tokenizer configuration](https://huggingface.co/BAAI/bge-small-en-v1.5/blob/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/tokenizer_config.json).

Machine-readable results: [six token configurations](token-chunking-validation.json), [character baseline audit](character-baseline-token-audit.json).
