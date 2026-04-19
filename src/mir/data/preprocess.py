# src/mir/data/preprocess.py
"""mir.data.preprocess

목적
- 가사 텍스트를 정규화(normalization)하고 토큰화(tokenization)합니다.
- (선택) 불용어(stopword) 제거를 수행합니다.
- 실험 파이프라인에서 '문서 토큰'과 '스트림 청크(2단어) 단위 토큰' 생성의 기반을 제공합니다.

입력/출력
- 입력: raw text(str) 또는 Document
- 출력: list[str] (토큰 리스트)

미지정(가정)
- 토크나이저 선택이 미지정이므로 표준 라이브러리 정규식 기반 토크나이저를 기본으로 사용합니다.
- 불용어 리스트가 미지정이므로, (a) 사용자가 파일로 제공하거나, (b) 매우 작은 영어 기본 리스트를 사용합니다.

주의
- 제안서 리스크 항목(2단어 청크에서 불용어 지배)은 전처리에서 '모든 불용어를 제거'하기보다,
  bigrams.py에서 "불용어로만 구성된 bigram"을 제거하는 편이 더 안전할 수 있습니다.
  본 모듈은 옵션으로 불용어 제거를 제공하되, 기본 동작은 보수적으로 유지합니다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Set, Union
import re

from .loaders import Document


# ---- 미지정(가정) 토크나이저: Unicode word token + 선택적 apostrophe 처리 ----
_TOKEN_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)?", flags=re.UNICODE)


def normalize_text(text: str, *, lowercase: bool = True) -> str:
    """텍스트 정규화.

    Args:
        text: 원문
        lowercase: 소문자화 여부(미지정 → 기본 True)

    Returns:
        정규화된 문자열
    """
    if text is None:
        return ""
    t = str(text)
    if lowercase:
        t = t.lower()
    # 공백 정리
    t = re.sub(r"\s+", " ", t).strip()
    return t


def tokenize(text: str) -> List[str]:
    """정규식 기반 토큰화.

    - 구두점/기호는 제거되고, 문자/숫자 기반 토큰만 남습니다.
    - 한국어/비라틴 문자도 유니코드 범위에서 가능한 한 유지합니다.

    Returns:
        토큰 리스트(빈 문자열 제외)
    """
    if not text:
        return []
    return [m.group(0) for m in _TOKEN_RE.finditer(text)]


def default_stopwords(locale: str = "en") -> Set[str]:
    """매우 작은 기본 불용어 집합.

    미지정인 불용어 리스트를 대체하기 위한 최소 안전장치입니다.
    정확한 실험 재현/성능 향상을 위해서는 프로젝트에서 명시적으로 불용어 파일을 제공하는 것을 권장합니다.

    Args:
        locale: 'en'만 부분 지원(그 외는 빈 집합)

    Returns:
        set[str]
    """
    if locale.lower() != "en":
        return set()

    # ---- 미지정(가정): 영어 중심 최소 리스트 ----
    return {
        "a", "an", "the",
        "and", "or", "but",
        "to", "of", "in", "on", "for", "with", "at", "by",
        "is", "am", "are", "was", "were", "be", "been", "being",
        "i", "you", "he", "she", "it", "we", "they",
        "me", "him", "her", "us", "them",
        "my", "your", "his", "her", "our", "their",
        "this", "that", "these", "those",
        "not", "no", "so",
    }


def load_stopwords(path: Optional[Union[str, Path]] = None, *, locale: str = "en") -> Set[str]:
    """불용어 집합을 로드합니다.

    Args:
        path: 불용어 파일 경로(한 줄에 한 단어). None이면 기본 불용어를 사용.
        locale: 기본 불용어 locale

    Returns:
        set[str]
    """
    if path is None:
        return default_stopwords(locale=locale)

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Stopword file not found: {p}")

    words: Set[str] = set()
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            w = line.strip()
            if not w or w.startswith("#"):
                continue
            words.add(w.lower())
    return words


def remove_stopwords(tokens: Sequence[str], stopwords: Set[str]) -> List[str]:
    """토큰에서 불용어를 제거합니다."""
    if not tokens:
        return []
    if not stopwords:
        return list(tokens)
    return [t for t in tokens if t not in stopwords]


def preprocess_text(
    text: str,
    *,
    lowercase: bool = True,
    stopwords: Optional[Set[str]] = None,
    remove_stopword_tokens: bool = False,
    min_token_len: int = 1,
) -> List[str]:
    """텍스트를 정규화하고 토큰화한 결과를 반환합니다.

    Args:
        text: 원문 텍스트
        lowercase: 소문자화 여부
        stopwords: 불용어 집합(없으면 빈 집합 취급)
        remove_stopword_tokens: True이면 개별 불용어 토큰을 제거
        min_token_len: 너무 짧은 토큰(예: 1글자) 제거

    Returns:
        list[str]
    """
    norm = normalize_text(text, lowercase=lowercase)
    toks = tokenize(norm)
    if min_token_len > 1:
        toks = [t for t in toks if len(t) >= min_token_len]
    if remove_stopword_tokens:
        toks = remove_stopwords(toks, stopwords or set())
    return toks


def preprocess_document(
    doc: Document,
    *,
    lowercase: bool = True,
    stopwords: Optional[Set[str]] = None,
    remove_stopword_tokens: bool = False,
    min_token_len: int = 1,
) -> List[str]:
    """Document 한 개를 전처리하여 토큰 리스트를 반환합니다."""
    return preprocess_text(
        doc.text,
        lowercase=lowercase,
        stopwords=stopwords,
        remove_stopword_tokens=remove_stopword_tokens,
        min_token_len=min_token_len,
    )


def build_vocabulary_size(docs_tokens: Sequence[Sequence[str]]) -> int:
    """코퍼스 토큰들로부터 vocabulary size(|V|)를 계산합니다."""
    vocab = set()
    for toks in docs_tokens:
        vocab.update(toks)
    return len(vocab)
