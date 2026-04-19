# src/mir/baselines/oracle_partition.py

"""
mir.baselines.oracle_partition

목적
- 스트림의 ground-truth label(A/B)을 사용하여
  완벽하게 분리된 서브쿼리를 구성하는 upper bound 베이스라인.

주의
- 실제 온라인 상황에서는 사용 불가
- 모델이 도달 가능한 이론적 상한선 성능을 측정하기 위한 실험용

입력
- BM25Backend
- StreamChunk 시퀀스

출력
- (resultsA, resultsB)
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

from mir.retrieval.bm25_backend import BM25Backend, RankedDoc
from mir.streaming.stream_generator import StreamChunk


def _build_oracle_queries(
    chunks: Sequence[StreamChunk],
    *,
    unique: bool = False,
) -> Tuple[List[str], List[str]]:
    """
    gt_label 기반으로 토큰 분리.
    """
    tokensA: List[str] = []
    tokensB: List[str] = []

    for ch in chunks:
        if ch.gt_label == "A":
            tokensA.extend([ch.w1, ch.w2])
        elif ch.gt_label == "B":
            tokensB.extend([ch.w1, ch.w2])
        else:
            raise ValueError(f"Invalid gt_label: {ch.gt_label}")

    if unique:
        tokensA = list(dict.fromkeys(tokensA))
        tokensB = list(dict.fromkeys(tokensB))

    return tokensA, tokensB


def oracle_partition_retrieval(
    backend: BM25Backend,
    *,
    top_k: int,
    chunks: Sequence[StreamChunk],
    unique: bool = False,
) -> Tuple[List[RankedDoc], List[RankedDoc]]:
    """
    Oracle partition 기반 dual BM25 검색.

    Returns:
        (resultsA, resultsB)
    """
    tokensA, tokensB = _build_oracle_queries(chunks, unique=unique)

    resultsA = backend.get_top_k(tokensA, top_k)
    resultsB = backend.get_top_k(tokensB, top_k)

    return resultsA, resultsB