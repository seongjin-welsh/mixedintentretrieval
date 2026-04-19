# src/mir/retrieval/bm25_backend.py
"""mir.retrieval.bm25_backend

목적
- BM25 검색 엔진(백엔드)의 최소 인터페이스를 정의합니다.
- 구현체 교체(인메모리 ↔ 역색인 기반)를 쉽게 하기 위한 추상 계층입니다.

입력/출력
- 입력: 문서 토큰(list[list[str]]), query 토큰(list[str])
- 출력: RankedDoc 리스트(점수 내림차순)

미지정(가정)
- 역색인 기반 대규모 백엔드(bm25_indexed.py)는 미구현(선택 사항)이며,
  본 인터페이스에 맞추면 쉽게 교체 가능하도록 설계합니다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence
from abc import ABC, abstractmethod


@dataclass(frozen=True)
class RankedDoc:
    """랭킹 결과의 한 항목."""

    doc_id: str
    score: float


class BM25Backend(ABC):
    """BM25 백엔드 추상 클래스."""

    @abstractmethod
    def build(self, doc_ids: Sequence[str], docs_tokens: Sequence[Sequence[str]]) -> None:
        """문서 토큰을 기반으로 인덱스를 구성합니다."""

    @abstractmethod
    def get_scores(self, query_tokens: Sequence[str]) -> List[float]:
        """쿼리에 대한 모든 문서의 스코어(문서 순서대로)를 반환합니다."""

    @abstractmethod
    def get_top_k(self, query_tokens: Sequence[str], k: int) -> List[RankedDoc]:
        """쿼리에 대한 상위 k개 결과를 반환합니다."""

    @property
    @abstractmethod
    def doc_ids(self) -> List[str]:
        """현재 인덱스에 들어있는 문서 ID 순서를 반환합니다."""
