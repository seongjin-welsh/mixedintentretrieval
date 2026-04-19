# src/mir/data/bigrams.py
"""mir.data.bigrams

목적
- 문서 토큰(list[str])에서 2단어 청크(연속 bigram)를 생성/필터링/샘플링합니다.
- 스트리밍 질의 생성(stream_generator.py)의 핵심 유틸리티입니다.

입력/출력
- 입력: list[str] tokens
- 출력: list[Bigram] 또는 BigramBag(샘플링 가능 객체)

미지정(가정)
- bigram 정의(연속/비연속)가 미지정이므로 기본은 "연속(contiguous)" bigram입니다.
- 불용어 처리 규칙이 미지정이므로 기본은 "둘 다 불용어인 bigram만 제거"합니다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, List, Optional, Sequence, Set, Tuple
import random
from collections import Counter

Bigram = Tuple[str, str]


def generate_bigrams(tokens: Sequence[str]) -> List[Bigram]:
    """연속 bigram 리스트를 생성합니다."""
    if len(tokens) < 2:
        return []
    return [(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)]


def is_stopword_bigram(bg: Bigram, stopwords: Set[str], *, mode: str = "both") -> bool:
    """불용어 bigram 여부를 판정합니다.

    Args:
        bg: (w1, w2)
        stopwords: 불용어 집합
        mode:
            - 'both': 둘 다 불용어이면 제거(기본, 제안서 리스크 완화와 정합)
            - 'any': 하나라도 불용어이면 제거(더 공격적)

    Returns:
        True이면 "제거 대상"으로 간주
    """
    if not stopwords:
        return False
    w1, w2 = bg
    if mode == "both":
        return (w1 in stopwords) and (w2 in stopwords)
    if mode == "any":
        return (w1 in stopwords) or (w2 in stopwords)
    raise ValueError("mode must be 'both' or 'any'.")


def filter_bigrams(
    bigrams: Sequence[Bigram],
    *,
    stopwords: Optional[Set[str]] = None,
    stopword_mode: str = "both",
) -> List[Bigram]:
    """bigram 리스트에 필터를 적용합니다."""
    sw = stopwords or set()
    out: List[Bigram] = []
    for bg in bigrams:
        if is_stopword_bigram(bg, sw, mode=stopword_mode):
            continue
        out.append(bg)
    return out


def bigram_counter(bigrams: Sequence[Bigram]) -> Counter[Bigram]:
    """bigram 빈도 Counter를 반환합니다."""
    return Counter(bigrams)


@dataclass(frozen=True)
class BigramBag:
    """bigram을 균등 샘플링할 수 있는 간단한 bag."""

    bigrams: Tuple[Bigram, ...]

    def __len__(self) -> int:
        return len(self.bigrams)

    def sample(self, rng: random.Random) -> Bigram:
        if not self.bigrams:
            raise ValueError("Cannot sample from an empty BigramBag.")
        return rng.choice(self.bigrams)

    def sample_many(self, n: int, rng: random.Random) -> List[Bigram]:
        if n <= 0:
            return []
        return [self.sample(rng) for _ in range(n)]


def build_bigram_bag(
    tokens: Sequence[str],
    *,
    stopwords: Optional[Set[str]] = None,
    stopword_mode: str = "both",
) -> BigramBag:
    """토큰에서 bigram을 생성한 뒤, 규칙에 따라 필터링하여 BigramBag으로 반환합니다."""
    bigrams = generate_bigrams(tokens)
    bigrams = filter_bigrams(bigrams, stopwords=stopwords, stopword_mode=stopword_mode)
    return BigramBag(tuple(bigrams))
