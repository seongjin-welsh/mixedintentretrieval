# src/mir/baselines/bm25_mixed.py
"""mir.baselines.bm25_mixed

목적
- 스트리밍 윈도우의 모든 토큰을 하나로 합친 '혼합 쿼리(mixed query)'를 구성하고,
  이를 BM25로 검색하는 베이스라인을 제공합니다.

입력/출력
- 입력: BM25Backend 인스턴스, window chunks 또는 OnlineSeparator
- 출력: list[RankedDoc] (top-k)

미지정(가정)
- 윈도우 쿼리 구성에서 '중복 토큰을 허용할지' 미지정이므로,
  기본은 중복을 허용합니다(윈도우 내 많이 등장하는 토큰이 더 강하게 반영됨).
"""

from __future__ import annotations

from typing import List, Sequence, Tuple, Optional

from mir.retrieval.bm25_backend import BM25Backend, RankedDoc
from mir.streaming.online_separator import OnlineSeparator
from mir.streaming.query_builder import window_tokens_from_chunks


def build_mixed_query_tokens(
    *,
    window_chunks: Optional[Sequence[Tuple[str, str]]] = None,
    separator: Optional[OnlineSeparator] = None,
    unique: bool = False,
) -> List[str]:
    """mixed query 토큰을 구성합니다."""
    if window_chunks is None and separator is None:
        raise ValueError("Provide either window_chunks or separator.")

    if window_chunks is None:
        window_chunks = separator.get_window_chunks()  # type: ignore[union-attr]

    toks = window_tokens_from_chunks(window_chunks)
    if unique:
        # 순서 보존 unique
        seen = set()
        uniq: List[str] = []
        for t in toks:
            if t in seen:
                continue
            seen.add(t)
            uniq.append(t)
        return uniq
    return toks


def bm25_mixed_retrieval(
    backend: BM25Backend,
    *,
    top_k: int,
    window_chunks: Optional[Sequence[Tuple[str, str]]] = None,
    separator: Optional[OnlineSeparator] = None,
    unique: bool = False,
) -> List[RankedDoc]:
    """BM25(mixed) 베이스라인 검색."""
    query_tokens = build_mixed_query_tokens(window_chunks=window_chunks, separator=separator, unique=unique)
    return backend.get_top_k(query_tokens, top_k)
