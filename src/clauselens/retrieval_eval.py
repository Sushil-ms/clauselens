"""Contract-scoped span retrieval metrics with explicit question denominators."""

import math
from dataclasses import dataclass

from clauselens.retrieval import SearchHit


@dataclass(frozen=True)
class RetrievalCase:
    document_id: str
    answer_spans: tuple[tuple[int, int], ...]
    ranking: tuple[SearchHit, ...]


def retrieval_metrics(cases: list[RetrievalCase], ks: list[int]) -> dict:
    """Recall/Hit/MRR average over answerable questions, including impossible hits.

    An annotation is recalled iff one retrieved chunk fully contains its span.
    Recall@k is macro over questions' annotation recalls; micro annotation recall
    is also reported. MRR uses the full supplied ranking; MRR@k is truncated.
    Repeated gold annotations retain their weight. Unanswerable questions are
    counted, excluded from relevance denominators, and never scored as successes.
    """
    if not ks or any(type(k) is not int or k <= 0 for k in ks):
        raise ValueError("ks must be nonempty positive integers")
    sums = {
        k: {"recall": 0.0, "hits": 0, "reciprocal_rank": 0.0, "annotations_recalled": 0}
        for k in sorted(set(ks))
    }
    answerable = annotations = unanswerable = no_relevant = recalled_full_ranking = 0
    reciprocal_ranks = []
    for case in cases:
        if any(h.chunk.document_id != case.document_id for h in case.ranking):
            raise ValueError("ranking contains a chunk from another contract")
        if len({h.chunk.chunk_id for h in case.ranking}) != len(case.ranking):
            raise ValueError("duplicate ranked chunk IDs")
        for start, end in case.answer_spans:
            if type(start) is not int or type(end) is not int or not 0 <= start < end:
                raise ValueError("invalid answer span")
        if not case.answer_spans:
            unanswerable += 1
            continue
        answerable += 1
        annotations += len(case.answer_spans)
        # Rank of the first single chunk containing each annotation (None = miss).
        ranks = [
            next(
                (
                    i
                    for i, h in enumerate(case.ranking, 1)
                    if h.chunk.start <= start and end <= h.chunk.end
                ),
                None,
            )
            for start, end in case.answer_spans
        ]
        first = min((r for r in ranks if r is not None), default=None)
        recalled_full_ranking += sum(r is not None for r in ranks)
        no_relevant += first is None
        reciprocal_ranks.append(1 / first if first else 0)
        for k, values in sums.items():
            recalled = sum(r is not None and r <= k for r in ranks)
            values["recall"] += recalled / len(ranks)
            values["hits"] += recalled > 0
            values["annotations_recalled"] += recalled
            values["reciprocal_rank"] += 1 / first if first and first <= k else 0
    return {
        "questions": len(cases),
        "answerable_questions": answerable,
        "unanswerable_questions": unanswerable,
        "answer_annotations": annotations,
        "answerable_without_relevant_chunk_in_ranking": no_relevant,
        "full_ranking_annotation_recall": recalled_full_ranking / annotations
        if annotations
        else None,
        "full_ranking_hit": (answerable - no_relevant) / answerable
        if answerable
        else None,
        "mrr": math.fsum(reciprocal_ranks) / answerable if answerable else None,
        "at_k": {
            str(k): {
                "recall": v["recall"] / answerable if answerable else None,
                "hit": v["hits"] / answerable if answerable else None,
                "mrr": v["reciprocal_rank"] / answerable if answerable else None,
                "micro_annotation_recall": v["annotations_recalled"] / annotations
                if annotations
                else None,
            }
            for k, v in sums.items()
        },
    }
