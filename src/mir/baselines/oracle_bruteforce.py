from itertools import product
from typing import List, Tuple
from mir.streaming.query_builder import window_tokens_from_chunks
from mir.evaluation.metrics import best_dual_alignment_metrics


def enumerate_partitions(n):
    # label symmetry 제거 위해 첫 chunk는 항상 A로 고정
    for bits in product([0, 1], repeat=n - 1):
        yield [0] + list(bits)


def oracle_bruteforce_partition(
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

    for partition in enumerate_partitions(n):

        groupA = [window_chunks[i] for i in range(n) if partition[i] == 0]
        groupB = [window_chunks[i] for i in range(n) if partition[i] == 1]

        if not groupA or not groupB:
            continue

        qA = window_tokens_from_chunks(groupA)
        qB = window_tokens_from_chunks(groupB)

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