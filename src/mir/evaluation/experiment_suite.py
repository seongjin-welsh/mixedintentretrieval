from __future__ import annotations
from typing import List, Dict
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt


def mean_std_ci(values):
    arr = np.array(values, dtype=float)
    mean = arr.mean()
    std = arr.std(ddof=1) if len(arr) > 1 else 0.0
    ci95 = 1.96 * std / np.sqrt(len(arr)) if len(arr) > 1 else 0.0
    return mean, std, ci95


def aggregate_trials(trial_results):
    final_hits = [r["final_hit"] for r in trial_results]
    final_mrrs = [r["final_mrr"] for r in trial_results]

    hit_mean, hit_std, hit_ci = mean_std_ci(final_hits)
    mrr_mean, mrr_std, mrr_ci = mean_std_ci(final_mrrs)

    return {
        "hit_mean": hit_mean,
        "hit_std": hit_std,
        "hit_ci95": hit_ci,
        "mrr_mean": mrr_mean,
        "mrr_std": mrr_std,
        "mrr_ci95": mrr_ci,
    }


def average_curve(curves: List[List[float]]):
    max_len = max(len(c) for c in curves)
    padded = []
    for c in curves:
        if len(c) < max_len:
            c = c + [c[-1]] * (max_len - len(c))
        padded.append(c)
    return np.mean(np.array(padded), axis=0)


def save_curve_plot(curve, title, path):
    plt.figure()
    plt.plot(curve)
    plt.title(title)
    plt.xlabel("Time step")
    plt.ylabel("Metric")
    plt.grid(True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path)
    plt.close()


def generate_latex_table(results_by_p: Dict[float, Dict], path: str):
    lines = []
    lines.append("\\begin{tabular}{c|cc}")
    lines.append("p & Hit@k & MRR@k \\\\ \\hline")

    for p, stats in results_by_p.items():
        lines.append(
            f"{p} & "
            f"{stats['hit_mean']:.4f} $\\pm$ {stats['hit_ci95']:.4f} & "
            f"{stats['mrr_mean']:.4f} $\\pm$ {stats['mrr_ci95']:.4f} \\\\"
        )

    lines.append("\\end{tabular}")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))