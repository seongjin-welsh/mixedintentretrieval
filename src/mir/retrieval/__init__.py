# src/mir/retrieval/__init__.py
"""mir.retrieval

목적
- BM25 검색 백엔드 인터페이스 및 구현체를 노출합니다.
- 실험/베이스라인/스트리밍 파이프라인에서 간단히 import 할 수 있게 합니다.
"""

from .bm25_backend import BM25Backend, RankedDoc
from .bm25_inmemory import InMemoryBM25Backend

__all__ = [
    "BM25Backend",
    "RankedDoc",
    "InMemoryBM25Backend",
]
