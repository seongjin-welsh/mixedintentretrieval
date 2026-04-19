from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import math
import heapq
from collections import Counter

from .bm25_backend import BM25Backend, RankedDoc

try:
    from rank_bm25 import BM25Okapi  # type: ignore
except Exception:  # pragma: no cover
    BM25Okapi = None  # type: ignore


@dataclass
class _FallbackBM25Index:
    """표준 라이브러리 기반 BM25 인덱스(폴백)."""

    doc_term_freqs: List[Dict[str, int]]
    doc_lens: List[int]
    idf: Dict[str, float]
    avg_dl: float
    k1: float
    b: float

    def scores(self, query_tokens: Sequence[str]) -> List[float]:
        if not query_tokens:
            return [0.0 for _ in self.doc_lens]

        qf = Counter(map(str, query_tokens))
        scores = [0.0 for _ in self.doc_lens]
        for term, q_count in qf.items():
            idf_t = self.idf.get(term)
            if idf_t is None:
                continue
            for i, tf_map in enumerate(self.doc_term_freqs):
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                dl = self.doc_lens[i]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / (self.avg_dl + 1e-12)))
                scores[i] += idf_t * (tf * (self.k1 + 1.0) / (denom + 1e-12)) * float(q_count)
        return scores


def _build_fallback_bm25(docs_tokens: Sequence[Sequence[str]], *, k1: float, b: float) -> _FallbackBM25Index:
    tf_maps: List[Dict[str, int]] = []
    doc_lens: List[int] = []
    df: Counter[str] = Counter()

    for toks in docs_tokens:
        toks_str = [str(t) for t in toks]
        tf = Counter(toks_str)
        tf_maps.append(dict(tf))
        dl = sum(tf.values())
        doc_lens.append(dl)
        df.update(set(tf.keys()))

    N = len(docs_tokens)
    avg_dl = float(sum(doc_lens)) / float(max(N, 1))

    # IDF: log((N - df + 0.5)/(df + 0.5) + 1)
    idf: Dict[str, float] = {}
    for term, dfi in df.items():
        idf[term] = math.log(((N - dfi + 0.5) / (dfi + 0.5)) + 1.0)

    return _FallbackBM25Index(
        doc_term_freqs=tf_maps,
        doc_lens=doc_lens,
        idf=idf,
        avg_dl=avg_dl,
        k1=float(k1),
        b=float(b),
    )


class InMemoryBM25Backend(BM25Backend):

    def __init__(self, *, k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25) -> None:
        self._k1 = float(k1)
        self._b = float(b)
        self._epsilon = float(epsilon)
        self._bm25 = None
        self._fallback: _FallbackBM25Index | None = None
        self._doc_ids: List[str] = []
        # ADDED: repeated BM25 query cache
        self._top_k_cache: Dict[tuple, List[RankedDoc]] = {}
        self._top_k_cache_max_size = 50000

    def _query_cache_key(self, query_tokens: Sequence[str], k: int):
        token_counts = Counter(map(str, query_tokens))
        return (tuple(sorted(token_counts.items())), int(k))

    @property
    def doc_ids(self) -> List[str]:
        return list(self._doc_ids)

    def build(self, doc_ids: Sequence[str], docs_tokens: Sequence[Sequence[str]]) -> None:
        if len(doc_ids) != len(docs_tokens):
            raise ValueError(
                f"doc_ids length ({len(doc_ids)}) must match docs_tokens length ({len(docs_tokens)})."
            )
        if not doc_ids:
            raise ValueError("Cannot build BM25 index on empty corpus.")

        self._doc_ids = [str(x) for x in doc_ids]
        corpus = [list(map(str, toks)) for toks in docs_tokens]
        self._top_k_cache.clear()

        if BM25Okapi is not None:
            self._bm25 = BM25Okapi(corpus, k1=self._k1, b=self._b, epsilon=self._epsilon)
            self._fallback = None
        else:
            self._bm25 = None
            self._fallback = _build_fallback_bm25(corpus, k1=self._k1, b=self._b)

    def _require_built(self) -> None:
        if self._bm25 is None and self._fallback is None:
            raise RuntimeError("BM25 backend is not built. Call build(doc_ids, docs_tokens) first.")

    def get_scores(self, query_tokens: Sequence[str]) -> List[float]:
        self._require_built()
        if self._bm25 is not None:
            scores = self._bm25.get_scores(list(map(str, query_tokens)))  # type: ignore[union-attr]
            return [float(s) for s in scores]
        # fallback
        assert self._fallback is not None
        return [float(s) for s in self._fallback.scores(query_tokens)]

    def get_top_k(self, query_tokens: Sequence[str], k: int) -> List[RankedDoc]:
        if k <= 0:
            return []

        key = self._query_cache_key(query_tokens, k)
        cached = self._top_k_cache.get(key)
        if cached is not None:
            return list(cached)

        scores = self.get_scores(query_tokens)
        k_eff = min(k, len(scores))
        ranked = heapq.nlargest(k_eff, enumerate(scores), key=lambda x: x[1])
        result = [RankedDoc(doc_id=self._doc_ids[i], score=float(score)) for i, score in ranked]

        if len(self._top_k_cache) >= self._top_k_cache_max_size:
            self._top_k_cache.clear()

        self._top_k_cache[key] = result
        return list(result)
