from typing import List, Tuple
from mir.retrieval.bm25_backend import RankedDoc
from mir.streaming.query_builder import window_tokens_from_chunks
from mir.evaluation.metrics import best_dual_alignment_metrics


def brute_force_split(
    backend,
    window_chunks,
    docA_id,
    docB_id,
    top_k,
):
    n = len(window_chunks)
    if n < 2:
        return {
            "resultsA": [],
            "resultsB": [],
            "query_A": [],
            "query_B": [],
            "alignment": "direct",
            "hit": 0.0,
            "mrr": 0.0,
        }

    best_score = (-1.0, -1.0)
    best_result = None

    for k in range(1, n):
        left = window_chunks[:k]
        right = window_chunks[k:]

        qA = window_tokens_from_chunks(left)
        qB = window_tokens_from_chunks(right)

        resA = backend.get_top_k(qA, top_k)
        resB = backend.get_top_k(qB, top_k)

        best = best_dual_alignment_metrics(
            resA,
            resB,
            docA_id=docA_id,
            docB_id=docB_id,
            k=top_k,
        )
        score = (best["hit"], best["mrr"])

        if score > best_score:
            best_score = score
            best_result = {
                "resultsA": resA,
                "resultsB": resB,
                "query_A": qA,
                "query_B": qB,
                "alignment": best["alignment"],
                "hit": best["hit"],
                "mrr": best["mrr"],
            }

    return best_result