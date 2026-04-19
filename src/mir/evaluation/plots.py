# src/mir/evaluation/plots.py

"""
mir.evaluation.plots

목적
- 실험 결과 시각화
- 성능 곡선 (Hit@k, MRR@k)
- Time-to-identification 분포

의존성
- matplotlib
- (선택) seaborn
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Optional
from pathlib import Path

import matplotlib.pyplot as plt


# -----------------------------------------------------------
# Utility
# -----------------------------------------------------------

def _ensure_path(path: Optional[str | Path]) -> Optional[Path]:
    if path is None:
        return None
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# -----------------------------------------------------------
# Metric Curve Plot
# -----------------------------------------------------------

def plot_metric_curve(
    xs: Sequence[int],
    ys: Sequence[float],
    *,
    metric_name: str,
    title: Optional[str] = None,
    save_path: Optional[str | Path] = None,
) -> None:
    """
    시간에 따른 성능 변화 플롯

    Args:
        xs: 시간축 (timestep)
        ys: metric 값
    """
    plt.figure()
    plt.plot(xs, ys)
    plt.xlabel("Time step")
    plt.ylabel(metric_name)
    if title:
        plt.title(title)
    plt.grid(True)

    path = _ensure_path(save_path)
    if path:
        plt.savefig(path)
        plt.close()
    else:
        plt.show()


# -----------------------------------------------------------
# TTI Distribution
# -----------------------------------------------------------

def plot_tti_distribution(
    ttis: Sequence[float],
    *,
    title: Optional[str] = None,
    save_path: Optional[str | Path] = None,
) -> None:
    """
    Time-to-identification 분포 시각화
    """
    filtered = [t for t in ttis if t >= 0]

    plt.figure()
    plt.hist(filtered, bins=20)
    plt.xlabel("Time-to-identification")
    plt.ylabel("Frequency")

    if title:
        plt.title(title)

    plt.grid(True)

    path = _ensure_path(save_path)
    if path:
        plt.savefig(path)
        plt.close()
    else:
        plt.show()


# -----------------------------------------------------------
# Multi-Model Comparison
# -----------------------------------------------------------

def plot_comparison_bar(
    results: Dict[str, float],
    *,
    title: str,
    ylabel: str,
    save_path: Optional[str | Path] = None,
) -> None:
    """
    모델 간 비교 바 차트

    Args:
        results:
            {"modelA": scoreA, "modelB": scoreB, ...}
    """
    names = list(results.keys())
    values = list(results.values())

    plt.figure()
    plt.bar(names, values)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(rotation=30)
    plt.grid(axis="y")

    path = _ensure_path(save_path)
    if path:
        plt.savefig(path)
        plt.close()
    else:
        plt.show()

# -----------------------------------------------------------
# Dual Gain by Trial
# -----------------------------------------------------------

def plot_dual_gain_by_trial(
    csv_path: str | Path,
    *,
    title: Optional[str] = None,
    save_path: Optional[str | Path] = None,
) -> None:
    import csv

    trial_indices = []
    dual_gains = []

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            trial_indices.append(int(row["trial_index"]))
            dual_gains.append(float(row["dual_gain"]))

    plt.figure()
    plt.plot(trial_indices, dual_gains)
    plt.xlabel("Trial")
    plt.ylabel("Dual Gain")

    if title:
        plt.title(title)

    plt.grid(True)

    path = _ensure_path(save_path)
    if path:
        plt.savefig(path)
        plt.close()
    else:
        plt.show()