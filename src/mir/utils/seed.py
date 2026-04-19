# src/mir/utils/seed.py

"""
mir.utils.seed

목적
- 실험 재현성을 위해 random seed를 고정
- Python random / numpy / (선택) torch 지원
"""

from __future__ import annotations

import random
from typing import Optional

try:
    import numpy as np
except Exception:
    np = None

try:
    import torch
except Exception:
    torch = None


def set_global_seed(seed: int, *, deterministic_torch: bool = False) -> None:
    """
    전역 랜덤 시드 고정

    Args:
        seed: 정수 seed
        deterministic_torch:
            True이면 torch에서 deterministic 설정 활성화
    """
    if seed < 0:
        raise ValueError("Seed must be non-negative.")

    random.seed(seed)

    if np is not None:
        np.random.seed(seed)

    if torch is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def make_rng(seed: Optional[int] = None) -> random.Random:
    """
    독립적인 random.Random 인스턴스 생성
    """
    if seed is None:
        return random.Random()
    return random.Random(seed)