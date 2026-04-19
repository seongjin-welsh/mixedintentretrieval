# src/mir/data/loaders.py
"""mir.data.loaders

목적
- 가사(lyrics) 코퍼스를 파일에서 로딩하여 Document 리스트로 변환합니다.
- 실험 파이프라인(전처리 → 인덱싱 → 스트림 생성)에 입력으로 사용하기 위한 1차 I/O 층입니다.

입력/출력
- 입력: CSV 또는 JSON/JSONL 파일 경로, 필드명(텍스트 필드/ID 필드 등)
- 출력: list[Document]

미지정(가정)
- 코퍼스 포맷이 제안서에 명시되지 않아, 아래를 "합리적 기본값"으로 가정합니다.
  - CSV: 헤더가 있고, 텍스트 필드(text_field)가 존재
  - JSON: (a) 리스트[dict] 또는 (b) dict 안에 documents/items 키가 있는 형태
  - JSONL: 한 줄에 한 개의 JSON object

의존성
- 표준 라이브러리만 사용합니다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union
import csv
import json


@dataclass(frozen=True)
class Document:
    """코퍼스의 한 문서를 나타내는 데이터 클래스."""

    doc_id: str
    text: str
    title: Optional[str] = None
    artist: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)


class CorpusFormatError(ValueError):
    """코퍼스 파일의 포맷 또는 필드가 기대와 다를 때 발생."""


def _as_path(path: Union[str, Path]) -> Path:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Corpus file not found: {p}")
    if not p.is_file():
        raise FileNotFoundError(f"Corpus path is not a file: {p}")
    return p


def _infer_format(path: Path, fmt: Optional[str]) -> str:
    if fmt:
        return fmt.lower()
    suf = path.suffix.lower()
    if suf in {".csv"}:
        return "csv"
    if suf in {".json"}:
        return "json"
    if suf in {".jsonl", ".ndjson", ".jl"}:
        return "jsonl"
    raise CorpusFormatError(
        "Could not infer corpus format from extension. Provide fmt='csv'|'json'|'jsonl'."
    )


def _pick(d: Mapping[str, Any], key: Optional[str], fallback_keys: Sequence[str]) -> Optional[Any]:
    if key and key in d:
        return d.get(key)
    for k in fallback_keys:
        if k in d:
            return d.get(k)
    return None


def load_corpus(
    path: Union[str, Path],
    *,
    fmt: Optional[str] = None,
    text_field: str = "text",
    id_field: Optional[str] = None,
    title_field: Optional[str] = None,
    artist_field: Optional[str] = None,
    encoding: str = "utf-8",
    max_docs: Optional[int] = None,
) -> List[Document]:
    """코퍼스 파일을 읽어 Document 리스트로 반환합니다.

    Args:
        path: 코퍼스 파일 경로
        fmt: 'csv'|'json'|'jsonl' (None이면 확장자로 추정)
        text_field: 본문 텍스트가 들어있는 필드명
        id_field: 문서 ID 필드명(없으면 자동 생성)
        title_field: 곡 제목 필드명(없으면 None)
        artist_field: 아티스트 필드명(없으면 None)
        encoding: 파일 인코딩
        max_docs: 로딩할 최대 문서 수(디버그/샘플링 용)

    Returns:
        list[Document]

    Raises:
        FileNotFoundError: 경로가 없거나 파일이 아닐 때
        CorpusFormatError: 필수 필드가 없거나 포맷이 지원되지 않을 때
    """
    p = _as_path(path)
    resolved_fmt = _infer_format(p, fmt)

    if resolved_fmt == "csv":
        docs = list(
            iter_corpus_csv(
                p,
                text_field=text_field,
                id_field=id_field,
                title_field=title_field,
                artist_field=artist_field,
                encoding=encoding,
                max_docs=max_docs,
            )
        )
    elif resolved_fmt == "json":
        docs = list(
            iter_corpus_json(
                p,
                text_field=text_field,
                id_field=id_field,
                title_field=title_field,
                artist_field=artist_field,
                encoding=encoding,
                max_docs=max_docs,
            )
        )
    elif resolved_fmt == "jsonl":
        docs = list(
            iter_corpus_jsonl(
                p,
                text_field=text_field,
                id_field=id_field,
                title_field=title_field,
                artist_field=artist_field,
                encoding=encoding,
                max_docs=max_docs,
            )
        )
    else:
        raise CorpusFormatError(f"Unsupported corpus format: {resolved_fmt}")

    _validate_documents(docs)
    return docs


def iter_corpus_csv(
    path: Union[str, Path],
    *,
    text_field: str,
    id_field: Optional[str],
    title_field: Optional[str],
    artist_field: Optional[str],
    encoding: str,
    max_docs: Optional[int],
) -> Iterator[Document]:
    """CSV 코퍼스를 순회하며 Document를 생성합니다."""
    p = _as_path(path)
    with p.open("r", encoding=encoding, newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise CorpusFormatError("CSV header is missing or empty.")

        for i, row in enumerate(reader):
            if max_docs is not None and i >= max_docs:
                break

            text = row.get(text_field)
            if text is None:
                raise CorpusFormatError(
                    f"CSV is missing text_field='{text_field}'. Available fields: {reader.fieldnames}"
                )
            text = str(text)

            doc_id = None
            if id_field:
                doc_id = row.get(id_field)
            if not doc_id:
                doc_id = row.get("doc_id") or row.get("id") or f"doc_{i}"

            title = row.get(title_field) if title_field else None
            artist = row.get(artist_field) if artist_field else None

            meta = {k: v for k, v in row.items() if k not in {text_field, id_field, title_field, artist_field}}
            yield Document(
                doc_id=str(doc_id),
                text=text,
                title=str(title) if title is not None else None,
                artist=str(artist) if artist is not None else None,
                meta=meta,
            )


def iter_corpus_json(
    path: Union[str, Path],
    *,
    text_field: str,
    id_field: Optional[str],
    title_field: Optional[str],
    artist_field: Optional[str],
    encoding: str,
    max_docs: Optional[int],
) -> Iterator[Document]:
    """JSON 코퍼스를 순회하며 Document를 생성합니다.

    지원 형태
    - list[dict]
    - dict with key in {'documents','items','data'} containing list[dict]
    """
    p = _as_path(path)
    with p.open("r", encoding=encoding) as f:
        obj = json.load(f)

    records: Any
    if isinstance(obj, list):
        records = obj
    elif isinstance(obj, dict):
        records = _pick(obj, None, ["documents", "items", "data"])
        if records is None:
            raise CorpusFormatError(
                "JSON root is a dict but no records list found under keys: documents/items/data."
            )
    else:
        raise CorpusFormatError("JSON root must be a list or a dict containing a list.")

    if not isinstance(records, list):
        raise CorpusFormatError("JSON records must be a list of objects/dicts.")

    for i, row in enumerate(records):
        if max_docs is not None and i >= max_docs:
            break
        if not isinstance(row, dict):
            raise CorpusFormatError(f"JSON record at index {i} is not an object/dict.")

        text = row.get(text_field)
        if text is None:
            raise CorpusFormatError(
                f"JSON record missing text_field='{text_field}' at index {i}. Keys: {sorted(row.keys())}"
            )

        doc_id = None
        if id_field:
            doc_id = row.get(id_field)
        if not doc_id:
            doc_id = row.get("doc_id") or row.get("id") or f"doc_{i}"

        title = row.get(title_field) if title_field else None
        artist = row.get(artist_field) if artist_field else None
        meta = {k: v for k, v in row.items() if k not in {text_field, id_field, title_field, artist_field}}

        yield Document(
            doc_id=str(doc_id),
            text=str(text),
            title=str(title) if title is not None else None,
            artist=str(artist) if artist is not None else None,
            meta=meta,
        )


def iter_corpus_jsonl(
    path: Union[str, Path],
    *,
    text_field: str,
    id_field: Optional[str],
    title_field: Optional[str],
    artist_field: Optional[str],
    encoding: str,
    max_docs: Optional[int],
) -> Iterator[Document]:
    """JSONL/NDJSON 코퍼스를 순회하며 Document를 생성합니다."""
    p = _as_path(path)
    with p.open("r", encoding=encoding) as f:
        for i, line in enumerate(f):
            if max_docs is not None and i >= max_docs:
                break
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise CorpusFormatError(f"Invalid JSONL at line {i+1}: {e}") from e

            if not isinstance(row, dict):
                raise CorpusFormatError(f"JSONL record at line {i+1} is not an object/dict.")

            text = row.get(text_field)
            if text is None:
                raise CorpusFormatError(
                    f"JSONL record missing text_field='{text_field}' at line {i+1}. Keys: {sorted(row.keys())}"
                )

            doc_id = None
            if id_field:
                doc_id = row.get(id_field)
            if not doc_id:
                doc_id = row.get("doc_id") or row.get("id") or f"doc_{i}"

            title = row.get(title_field) if title_field else None
            artist = row.get(artist_field) if artist_field else None
            meta = {k: v for k, v in row.items() if k not in {text_field, id_field, title_field, artist_field}}

            yield Document(
                doc_id=str(doc_id),
                text=str(text),
                title=str(title) if title is not None else None,
                artist=str(artist) if artist is not None else None,
                meta=meta,
            )


def _validate_documents(docs: Sequence[Document]) -> None:
    if not docs:
        raise CorpusFormatError("Corpus is empty.")
    bad = [d.doc_id for d in docs if not d.text or not str(d.text).strip()]
    if bad:
        raise CorpusFormatError(f"Corpus contains empty text for doc_ids: {bad[:5]}{'...' if len(bad)>5 else ''}")
