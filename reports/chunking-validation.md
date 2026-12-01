# Initial chunking validation benchmark

Dataset SHA-256: `ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae`.
Git SHA: `f4c56587fc9982c85d6d27f0cb1e9410d280b3cf`; working tree dirty: `False`.
Python 3.12.16; total execution 0.700 seconds.

Original partition: 412 training / 98 held-out contracts. Validation: 77 contracts; fit: 335. Only validation annotations were scored (2,023 answer spans). The full-dataset integrity harness was run separately, not used for parameter selection.

| Size (chars) | Overlap | Contained | Partial only | Uncovered | Chunks | Mean length | Seconds |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0% | 57.39% | 42.61% | 0 | 7,708 | 497.6 | 0.0899 |
| 500 | 10% | 62.58% | 37.42% | 0 | 8,552 | 498.1 | 0.0920 |
| 500 | 20% | 66.34% | 33.66% | 0 | 9,604 | 498.6 | 0.0958 |
| 1000 | 0% | 74.99% | 25.01% | 0 | 3,877 | 989.3 | 0.0406 |
| 1000 | 10% | 82.11% | 17.89% | 0 | 4,291 | 992.1 | 0.0478 |
| 1000 | 20% | 86.26% | 13.74% | 0 | 4,815 | 993.4 | 0.0495 |
| 2000 | 0% | 86.70% | 13.30% | 0 | 1,958 | 1958.9 | 0.0226 |
| 2000 | 10% | 93.28% | 6.72% | 0 | 2,161 | 1967.8 | 0.0250 |
| 2000 | 20% | 96.00% | 4.00% | 0 | 2,415 | 1975.5 | 0.0280 |
| 4000 | 0% | 92.49% | 7.51% | 0 | 999 | 3839.5 | 0.0144 |
| 4000 | 10% | 98.07% | 1.93% | 0 | 1,097 | 3868.4 | 0.0147 |
| 4000 | 20% | 99.31% | 0.69% | 0 | 1,220 | 3893.5 | 0.0166 |

## Recommendation

Use **4,000 characters with 20% overlap (800 characters)** as the initial coverage-oriented baseline: 2,009/2,023 spans fully contained (99.31%), 14 partial-only, and 1,220 chunks. This maximizes containment in this grid. For a smaller-context comparator, retain 2,000/20% (96.00% containment, 2,415 chunks). These are validation-derived choices, not held-out results or claims of retrieval superiority.

## Limitations

- Full source coverage makes zero-overlap uncovered counts zero for valid spans. Not-fully-contained counts expose split or oversized answers; the JSON reports both definitions explicitly.
- Large chunks improve containment but can dilute retrieval, increase per-result context/token cost, and include irrelevant clauses. No retrieval, answer quality, latency, or model-token experiment was run.
- Micro averaging weights frequent categories and duplicated annotations more heavily. No-answer questions and abstention are outside these metrics.
- This small validation sample and repeated configuration comparisons can overfit. Keep the held-out test partition untouched; do not infer test quality from these results.
- Title hashing groups identical titles, not near-duplicate contracts or templates. This milestone does not alter the mandated original split or deduplicate the dataset.
- Character slicing can divide words or graphemes; no tokenizer or clause-aware boundary detection is used.
- Timings are single local wall-clock measurements, not robust performance estimates. JSON timestamps and elapsed times vary between runs.
- Provenance describes the instant of the benchmark run, before its output is written. A later report-only commit necessarily has a different SHA. Source fingerprints cover only the explicitly listed benchmark, chunker, metric, loader, and dependency files; they are not a whole-working-tree fingerprint and exclude tests, documentation, reports, ignored files, installed build tools, and environment state. Dirty status detects tracked/untracked nonignored changes but cannot identify their contents. Preserve the referenced commit and dataset bytes; fingerprints alone cannot reconstruct source.

Full machine-readable results and provenance: [chunking-validation.json](chunking-validation.json).
