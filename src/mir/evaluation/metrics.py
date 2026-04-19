from __future__ import annotations

from typing import List, Sequence, Tuple, Optional
from mir.retrieval.bm25_backend import RankedDoc


# -----------------------------------------------------------
# Basic Ranking Metrics
# -----------------------------------------------------------

def hit_at_k(
    ranked_docs: Sequence[RankedDoc],
    *,
    target_doc_id: str,
    k: int,
) -> float:
    """
    Hit@k: target이 top-k 안에 존재하면 1.0, 아니면 0.0
    """
    for r in ranked_docs[:k]:
        if r.doc_id == target_doc_id:
            return 1.0
    return 0.0


def reciprocal_rank_at_k(
    ranked_docs: Sequence[RankedDoc],
    *,
    target_doc_id: str,
    k: int,
) -> float:
    """
    MRR@k용 reciprocal rank 계산.
    """
    for i, r in enumerate(ranked_docs[:k]):
        if r.doc_id == target_doc_id:
            return 1.0 / float(i + 1)
    return 0.0


# -----------------------------------------------------------
# Dual Retrieval Metrics (A/B 동시 평가)
# -----------------------------------------------------------

def dual_hit_at_k(
    resultsA: Sequence[RankedDoc],
    resultsB: Sequence[RankedDoc],
    *,
    docA_id: str,
    docB_id: str,
    k: int,
) -> float:
    """
    A-query가 docA를, B-query가 docB를 맞추는지 평가.
    둘 다 성공하면 1, 아니면 0.
    """
    hitA = hit_at_k(resultsA, target_doc_id=docA_id, k=k)
    hitB = hit_at_k(resultsB, target_doc_id=docB_id, k=k)
    return 1.0 if (hitA == 1.0 and hitB == 1.0) else 0.0


def dual_mrr_at_k(
    resultsA: Sequence[RankedDoc],
    resultsB: Sequence[RankedDoc],
    *,
    docA_id: str,
    docB_id: str,
    k: int,
) -> float:
    """
    dual MRR: 두 reciprocal rank의 평균
    """
    rrA = reciprocal_rank_at_k(resultsA, target_doc_id=docA_id, k=k)
    rrB = reciprocal_rank_at_k(resultsB, target_doc_id=docB_id, k=k)
    return 0.5 * (rrA + rrB)


def best_dual_alignment_metrics(
    resultsA: Sequence[RankedDoc],
    resultsB: Sequence[RankedDoc],
    *,
    docA_id: str,
    docB_id: str,
    k: int,
):
    direct_hit = dual_hit_at_k(
        resultsA,
        resultsB,
        docA_id=docA_id,
        docB_id=docB_id,
        k=k,
    )
    direct_mrr = dual_mrr_at_k(
        resultsA,
        resultsB,
        docA_id=docA_id,
        docB_id=docB_id,
        k=k,
    )

    swapped_hit = dual_hit_at_k(
        resultsA,
        resultsB,
        docA_id=docB_id,
        docB_id=docA_id,
        k=k,
    )
    swapped_mrr = dual_mrr_at_k(
        resultsA,
        resultsB,
        docA_id=docB_id,
        docB_id=docA_id,
        k=k,
    )

    if swapped_mrr > direct_mrr:
        return {
            "alignment": "swapped",
            "hit": swapped_hit,
            "mrr": swapped_mrr,
            "aligned_resultsA": resultsB,
            "aligned_resultsB": resultsA,
        }

    return {
        "alignment": "direct",
        "hit": direct_hit,
        "mrr": direct_mrr,
        "aligned_resultsA": resultsA,
        "aligned_resultsB": resultsB,
    }


# -----------------------------------------------------------
# Time to Identification (TTI)
# -----------------------------------------------------------

def time_to_identification(
    history: Sequence[Tuple[Sequence[RankedDoc], Sequence[RankedDoc]]],
    *,
    docA_id: str,
    docB_id: str,
    k: int,
) -> Optional[int]:
    """
    1-based chunk time.
    최초로 두 문서가 동시에 식별된 시점 반환.
    """

    for t, (resA, resB) in enumerate(history, start=1):
        best = best_dual_alignment_metrics(
            resA,
            resB,
            docA_id=docA_id,
            docB_id=docB_id,
            k=k,
        )
        if best["hit"] == 1.0:
            return t
    return None