# src/mir/utils/logging.py

"""
mir.utils.logging

목적
- 실험 결과 및 메타데이터를 JSONL 또는 SQLite로 저장
- reproducibility 및 사후 분석 지원

지원
- JSONLLogger
- SQLiteLogger
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, Optional


# -----------------------------------------------------------
# JSONL Logger
# -----------------------------------------------------------

class JSONLLogger:
    """
    JSON Lines 형식으로 로그를 append하는 간단한 로거.
    """

    def __init__(self, filepath: str | Path) -> None:
        self.filepath = Path(filepath)
        self.filepath.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: Dict[str, Any]) -> None:
        """
        record를 한 줄 JSON으로 저장
        """
        with self.filepath.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# -----------------------------------------------------------
# SQLite Logger
# -----------------------------------------------------------

class SQLiteLogger:
    """
    SQLite DB에 실험 결과 저장.
    """

    def __init__(self, db_path: str | Path, table_name: str = "runs") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.table_name = table_name

        self._conn = sqlite3.connect(self.db_path)
        self._create_table()

    def _create_table(self) -> None:
        """
        기본 schema 생성
        """
        query = f"""
        CREATE TABLE IF NOT EXISTS {self.table_name} (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            config TEXT,
            metrics TEXT
        )
        """
        self._conn.execute(query)
        self._conn.commit()

    def log(
        self,
        *,
        config: Dict[str, Any],
        metrics: Dict[str, Any],
    ) -> None:
        """
        config와 metrics를 JSON 문자열로 저장
        """
        query = f"""
        INSERT INTO {self.table_name} (config, metrics)
        VALUES (?, ?)
        """
        self._conn.execute(
            query,
            (
                json.dumps(config, ensure_ascii=False),
                json.dumps(metrics, ensure_ascii=False),
            ),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()