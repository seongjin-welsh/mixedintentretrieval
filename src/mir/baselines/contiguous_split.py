# src/mir/baselines/contiguous_split.py

"""
mir.baselines.contiguous_split

목적
- 현재 sliding window를 시간 순서 기준으로 절반으로 나누어
  앞부분 -> queryA, 뒷부분 -> queryB 로 사용하는 단순 베이스라인.

설계 의도
- 온라인 분리기 없이도 "dual query" 실험이 가능하도록 함
- 시간 연속성이 존재할 경우 어느 정도 작동 가능
- 완전히 섞인 스트림에서는 성능이 낮을 것으로 예상 (비교 기준용)

입력
- BM25Backend
- window_chunks 또는 OnlineSeparator

출력
- (resultsA, resultsB)
"""

from __future__ import annotations

from typing import List, Sequence, Tuple, Optional

from mir.retrieval.bm25_backend import BM25Backend, RankedDoc
from mir.streaming.online_separator import OnlineSeparator
from mir.streaming.query_builder import window_tokens_from_chunks


def _split_window_chunks(
    window_chunks: Sequence[Tuple[str, str]],
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """
    시간 순서 기준 절반 분할.
    """
    n = len(window_chunks)
    if n == 0:
        return [], []

    mid = n // 2
    first = list(window_chunks[:mid])
    second = list(window_chunks[mid:])
    return first, second


def contiguous_split_retrieval(
    backend: BM25Backend,
    *,
    top_k: int,
    window_chunks: Optional[Sequence[Tuple[str, str]]] = None,
    separator: Optional[OnlineSeparator] = None,
    unique: bool = False,
) -> Tuple[List[RankedDoc], List[RankedDoc]]:
    """
    contiguous split baseline 검색.

    Returns:
        (resultsA, resultsB)
    """
    if window_chunks is None and separator is None:
        raise ValueError("Provide either window_chunks or separator.")

    if window_chunks is None:
        window_chunks = separator.get_window_chunks()  # type: ignore

    first_half, second_half = _split_window_chunks(window_chunks)

    tokensA = window_tokens_from_chunks(first_half)
    tokensB = window_tokens_from_chunks(second_half)

    if unique:
        tokensA = list(dict.fromkeys(tokensA))
        tokensB = list(dict.fromkeys(tokensB))

    resultsA = backend.get_top_k(tokensA, top_k)
    resultsB = backend.get_top_k(tokensB, top_k)

    return resultsA, resultsB