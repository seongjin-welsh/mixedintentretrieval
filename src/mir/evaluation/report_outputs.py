from __future__ import annotations

import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt

from mir.baselines.contiguous_bruteforce import brute_force_split
from mir.baselines.oracle_bruteforce import oracle_bruteforce_partition


def ensure_results_dirs(root):
    root = Path(root)
    dirs = {
        "root": root,
        "tables": root / "tables",
        "plots": root / "plots",
        "trial_logs": root / "trial_logs",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def _mean(values):
    vals = [v for v in values if v is not None]
    return (sum(vals) / len(vals)) if vals else None


def _safe_div(numer, denom):
    if denom in (0, None):
        return None
    return numer / denom


def _write_csv(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def save_experimental_setup_summary(path, proposal_setup, actual_setup):
    ordered_keys = [
        "Corpus",
        "Number of trials per p",
        "p values",
        "T",
        "chunk size",
        "window size W",
        "stickiness s",
        "retrieve_every",
        "top-k",
        "oracle max n",
        "stopword filtering",
    ]

    rows = []
    for key in ordered_keys:
        proposal_value = proposal_setup.get(key, "")
        actual_value = actual_setup.get(key, "")
        note = ""
        if key == "chunk size" and proposal_value != actual_value:
            note = "Proposal used chunk size 2; actual run uses configured chunk size."
        elif proposal_value != actual_value:
            note = "proposal vs actual differ"
        rows.append([key, proposal_value, actual_value, note])

    _write_csv(path, ["setting", "proposal", "actual", "note"], rows)


def save_main_method_comparison_table(path, comparison_rows_by_p):
    rows = []
    for p in sorted(comparison_rows_by_p):
        data = comparison_rows_by_p[p]
        online_ever = [1.0 if row["online_tti"] is not None else 0.0 for row in data]
        rows.append([
            p,
            _mean([row["single_joint_hit"] for row in data]),
            _mean([row["online_hit"] for row in data]),
            _mean(online_ever),
            _mean([row["online_tti"] for row in data]),
            _mean([row["contig_hit"] for row in data]),
            _mean([row["contig_tti"] for row in data]),
            _mean([row["oracle_hit"] for row in data]),
            _mean([row["oracle_tti"] for row in data]),
        ])

    _write_csv(
        path,
        [
            "p",
            "Single mixed BM25 joint Hit@10",
            "Online final dual Hit@10",
            "Online ever-success rate",
            "Online mean TTI",
            "Contiguous final Hit@10",
            "Contiguous mean TTI",
            "Oracle final Hit@10",
            "Oracle mean TTI",
        ],
        rows,
    )


def save_stability_table(path, comparison_rows_by_p):
    rows = []
    for p in sorted(comparison_rows_by_p):
        data = comparison_rows_by_p[p]
        ever_rate = _mean([1.0 if row["online_tti"] is not None else 0.0 for row in data])
        final_rate = _mean([row["online_hit"] for row in data])
        transient_rate = _mean([
            1.0 if (row["online_tti"] is not None and row["online_hit"] < 1.0) else 0.0
            for row in data
        ])
        retention_ratio = _safe_div(final_rate, ever_rate)
        rows.append([p, ever_rate, final_rate, transient_rate, retention_ratio])

    _write_csv(
        path,
        [
            "p",
            "online ever-hit rate",
            "online final-hit rate",
            "first-hit but final-fail rate",
            "final/ever retention ratio",
        ],
        rows,
    )


def save_gap_to_upper_bound_table(path, comparison_rows_by_p):
    rows = []
    for p in sorted(comparison_rows_by_p):
        data = comparison_rows_by_p[p]
        online_hit = _mean([row["online_hit"] for row in data])
        contig_hit = _mean([row["contig_hit"] for row in data])
        oracle_hit = _mean([row["oracle_hit"] for row in data])
        online_tti = _mean([row["online_tti"] for row in data])
        contig_tti = _mean([row["contig_tti"] for row in data])
        oracle_tti = _mean([row["oracle_tti"] for row in data])

        rows.append([
            p,
            None if contig_hit is None or online_hit is None else contig_hit - online_hit,
            None if oracle_hit is None or online_hit is None else oracle_hit - online_hit,
            None if online_tti is None or contig_tti is None else online_tti - contig_tti,
            None if online_tti is None or oracle_tti is None else online_tti - oracle_tti,
        ])

    _write_csv(
        path,
        [
            "p",
            "online vs contiguous hit gap",
            "online vs oracle hit gap",
            "online vs contiguous TTI gap",
            "online vs oracle TTI gap",
        ],
        rows,
    )


def save_per_step_curve_csv(path, steps, series_by_name):
    header = ["step"] + list(series_by_name.keys())
    rows = []
    for idx, step in enumerate(steps):
        row = [step]
        for name in series_by_name:
            row.append(series_by_name[name][idx])
        rows.append(row)
    _write_csv(path, header, rows)


def plot_per_step_hit_curve(*, steps, series_by_name, title, save_path):
    plt.figure()
    for name, values in series_by_name.items():
        plt.plot(steps, values, label=name)
    plt.xlabel("time step")
    plt.ylabel("mean hit rate")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_tti_cdf(*, tti_by_name, title, save_path):
    plt.figure()
    for name, ttis in tti_by_name.items():
        vals = sorted(t for t in ttis if t is not None)
        if not vals:
            continue
        ys = [(i + 1) / float(len(vals)) for i in range(len(vals))]
        plt.plot(vals, ys, label=name)
    plt.xlabel("TTI")
    plt.ylabel("cumulative proportion")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_final_success_vs_p(*, comparison_rows_by_p, save_path):
    ps = sorted(comparison_rows_by_p)
    single_vals = [_mean([row["single_joint_hit"] for row in comparison_rows_by_p[p]]) for p in ps]
    online_vals = [_mean([row["online_hit"] for row in comparison_rows_by_p[p]]) for p in ps]
    contig_vals = [_mean([row["contig_hit"] for row in comparison_rows_by_p[p]]) for p in ps]
    oracle_vals = [_mean([row["oracle_hit"] for row in comparison_rows_by_p[p]]) for p in ps]

    plt.figure()
    plt.plot(ps, single_vals, marker="o", label="single mixed")
    plt.plot(ps, online_vals, marker="o", label="online")
    plt.plot(ps, contig_vals, marker="o", label="contiguous")
    plt.plot(ps, oracle_vals, marker="o", label="oracle")
    plt.xlabel("p")
    plt.ylabel("final joint Hit@10")
    plt.title("Final success vs p")
    plt.grid(True)
    plt.legend()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_stability_bars(*, comparison_rows_by_p, save_path):
    ps = sorted(comparison_rows_by_p)
    ever_vals = [_mean([1.0 if row["online_tti"] is not None else 0.0 for row in comparison_rows_by_p[p]]) for p in ps]
    final_vals = [_mean([row["online_hit"] for row in comparison_rows_by_p[p]]) for p in ps]

    xs = list(range(len(ps)))
    width = 0.35

    plt.figure()
    plt.bar([x - width / 2 for x in xs], ever_vals, width=width, label="ever success")
    plt.bar([x + width / 2 for x in xs], final_vals, width=width, label="final success")
    plt.xticks(xs, [str(p) for p in ps])
    plt.xlabel("p")
    plt.ylabel("rate")
    plt.title("Online stability vs p")
    plt.grid(True, axis="y")
    plt.legend()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def _measure_runtime(func, *, backend, window_chunks, docA_id, docB_id, top_k, repeats):
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        func(
            backend=backend,
            window_chunks=window_chunks,
            docA_id=docA_id,
            docB_id=docB_id,
            top_k=top_k,
        )
        durations.append(time.perf_counter() - start)
    return sum(durations) / float(len(durations))


def save_runtime_scaling_outputs(*, backend, stream_chunks, docA_id, docB_id, top_k, csv_path, plot_path, repeats=1):
    ns = [4, 6, 8, 10, 12, 14]
    ns = [n for n in ns if n <= len(stream_chunks)]

    rows = []
    contiguous_times = []
    oracle_times = []

    for n in ns:
        subset = stream_chunks[:n]
        contig_t = _measure_runtime(
            brute_force_split,
            backend=backend,
            window_chunks=subset,
            docA_id=docA_id,
            docB_id=docB_id,
            top_k=top_k,
            repeats=repeats,
        )
        oracle_t = _measure_runtime(
            oracle_bruteforce_partition,
            backend=backend,
            window_chunks=subset,
            docA_id=docA_id,
            docB_id=docB_id,
            top_k=top_k,
            repeats=repeats,
        )
        contiguous_times.append(contig_t)
        oracle_times.append(oracle_t)
        rows.append([n, contig_t, oracle_t])

    _write_csv(csv_path, ["n", "contiguous_runtime_seconds", "oracle_runtime_seconds"], rows)

    plt.figure()
    plt.plot(ns, contiguous_times, marker="o", label="contiguous")
    plt.plot(ns, oracle_times, marker="o", label="oracle")
    plt.yscale("log")
    plt.xlabel("n")
    plt.ylabel("runtime (seconds, log scale)")
    plt.title("Runtime scaling")
    plt.grid(True)
    plt.legend()
    plot_path = Path(plot_path)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, bbox_inches="tight")
    plt.close()
