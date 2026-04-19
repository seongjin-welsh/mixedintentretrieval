# src/mir/utils/timer.py

"""
mir.utils.timer

목적
- 코드 블록 실행 시간 측정
- 실험 런타임 비교 및 분석용
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator, Optional


class Timer:
    """
    간단한 수동 타이머 클래스
    """

    def __init__(self) -> None:
        self._start: Optional[float] = None
        self._elapsed: float = 0.0

    def start(self) -> None:
        if self._start is not None:
            raise RuntimeError("Timer already started.")
        self._start = time.perf_counter()

    def stop(self) -> float:
        if self._start is None:
            raise RuntimeError("Timer not started.")
        end = time.perf_counter()
        self._elapsed += end - self._start
        self._start = None
        return self._elapsed

    def reset(self) -> None:
        self._start = None
        self._elapsed = 0.0

    @property
    def elapsed(self) -> float:
        return self._elapsed


# -----------------------------------------------------------
# Context Manager
# -----------------------------------------------------------

@contextmanager
def time_block() -> Iterator[float]:
    """
    with time_block() as t:
        ...
    """
    start = time.perf_counter()
    yield start
    end = time.perf_counter()
    duration = end - start
    print(f"[TIMER] Elapsed: {duration:.6f} sec")