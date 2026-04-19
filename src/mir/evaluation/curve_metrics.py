from __future__ import annotations
from typing import List, Sequence, Tuple
from mir.retrieval.bm25_backend import RankedDoc


def hit_at_k_single(ranked, target, k):
    for r in ranked[:k]:
        if r.doc_id == target:
            return 1.0
    return 0.0


def mrr_at_k_single(ranked, target, k):
    for i, r in enumerate(ranked[:k]):
        if r.doc_id == target:
            return 1.0 / (i + 1)
    return 0.0


def compute_curve_metrics(
    history: Sequence[Tuple[List[RankedDoc], List[RankedDoc]]],
    docA_id: str,
    docB_id: str,
    k: int,
):
    hit_curve = []
    mrr_curve = []

    for resA, resB in history:
        hitA = hit_at_k_single(resA, docA_id, k)
        hitB = hit_at_k_single(resB, docB_id, k)
        hit_curve.append(1.0 if hitA == 1.0 and hitB == 1.0 else 0.0)

        rrA = mrr_at_k_single(resA, docA_id, k)
        rrB = mrr_at_k_single(resB, docB_id, k)
        mrr_curve.append(0.5 * (rrA + rrB))

    return hit_curve, mrr_curve