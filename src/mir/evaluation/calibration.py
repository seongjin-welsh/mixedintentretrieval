from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from mir.streaming.stream_generator import build_chunks


def round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def iter_fixed_windows(tokens: Sequence[str], window_size: int) -> List[List[str]]:
    windows: List[List[str]] = []
    i = 0
    while i + window_size <= len(tokens):
        windows.append(list(tokens[i:i + window_size]))
        i += window_size
    return windows


def eval_query_top1_and_mrr(
    backend,
    query_tokens: Sequence[str],
    target_doc_id: str,
    k: int,
) -> Tuple[float, float]:
    ranked = backend.get_top_k(list(query_tokens), k)

    top1 = 1.0 if ranked and ranked[0].doc_id == target_doc_id else 0.0

    rr = 0.0
    for i, r in enumerate(ranked[:k]):
        if r.doc_id == target_doc_id:
            rr = 1.0 / float(i + 1)
            break

    return top1, rr


def evaluate_window_size_for_doc(
    *,
    backend,
    doc_id: str,
    tokens: Sequence[str],
    max_window_size: int,
    pass_threshold: float,
    k: int,
) -> Tuple[List[Dict], Optional[int]]:
    rows: List[Dict] = []
    min_window_size: Optional[int] = None

    for window_size in range(1, max_window_size + 1):
        windows = iter_fixed_windows(tokens, window_size)

        if not windows:
            rows.append({
                "doc_id": doc_id,
                "window_size": window_size,
                "num_queries": 0,
                "avg_top1": None,
                "avg_mrr": None,
                "passed": False,
            })
            continue

        top1_list: List[float] = []
        mrr_list: List[float] = []

        for window in windows:
            top1, mrr = eval_query_top1_and_mrr(
                backend=backend,
                query_tokens=window,
                target_doc_id=doc_id,
                k=k,
            )
            top1_list.append(top1)
            mrr_list.append(mrr)

        avg_top1 = float(np.mean(top1_list))
        avg_mrr = float(np.mean(mrr_list))

        passed = avg_top1 >= pass_threshold

        rows.append({
            "doc_id": doc_id,
            "window_size": window_size,
            "num_queries": len(windows),
            "avg_top1": avg_top1,
            "avg_mrr": avg_mrr,
            "passed": passed,
        })

        if passed and min_window_size is None:
            min_window_size = window_size

    return rows, min_window_size


def evaluate_chunk_size_for_doc(
    *,
    backend,
    doc_id: str,
    tokens: Sequence[str],
    window_size: int,
    pass_threshold: float,
    k: int,
) -> Tuple[List[Dict], Optional[int], Optional[int]]:
    rows: List[Dict] = []
    min_chunk_size: Optional[int] = None
    final_chunk_size: Optional[int] = None

    windows = iter_fixed_windows(tokens, window_size)
    if not windows:
        return rows, None, None

    for chunk_size in range(1, window_size + 1):
        top1_list: List[float] = []
        mrr_list: List[float] = []
        num_chunks = 0

        for window in windows:
            chunks = build_chunks(window, chunk_size)   # leftover token discard

            for chunk in chunks:
                top1, mrr = eval_query_top1_and_mrr(
                    backend=backend,
                    query_tokens=chunk,
                    target_doc_id=doc_id,
                    k=k,
                )
                top1_list.append(top1)
                mrr_list.append(mrr)
                num_chunks += 1

        if num_chunks == 0:
            rows.append({
                "doc_id": doc_id,
                "window_size": window_size,
                "chunk_size": chunk_size,
                "num_queries": 0,
                "avg_top1": None,
                "avg_mrr": None,
                "passed": False,
                "final_chunk_size_candidate": None,
            })
            continue

        avg_top1 = float(np.mean(top1_list))
        avg_mrr = float(np.mean(mrr_list))
        passed = avg_top1 >= pass_threshold

        candidate = None
        if passed:
            candidate = max(1, round_half_up(chunk_size / 2.0))

        rows.append({
            "doc_id": doc_id,
            "window_size": window_size,
            "chunk_size": chunk_size,
            "num_queries": num_chunks,
            "avg_top1": avg_top1,
            "avg_mrr": avg_mrr,
            "passed": passed,
            "final_chunk_size_candidate": candidate,
        })

        if passed and min_chunk_size is None:
            min_chunk_size = chunk_size
            final_chunk_size = max(1, round_half_up(chunk_size / 2.0))

    return rows, min_chunk_size, final_chunk_size


def _write_csv(path: Path, rows: List[Dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def calibrate_global_window_and_chunk(
    *,
    backend,
    doc_ids: Sequence[str],
    doc_tokens: Sequence[Sequence[str]],
    sample_size: int = 100,
    max_window_size: int = 20,
    pass_threshold: float = 0.9,
    k: int = 10,
    seed: int = 42,
    aggregation_quantile: float = 0.9,
    output_dir: str = "outputs/calibration",
):
    rng = random.Random(seed)

    eligible = [
        (doc_id, list(tokens))
        for doc_id, tokens in zip(doc_ids, doc_tokens)
        if len(tokens) >= 1
    ]
    if not eligible:
        raise ValueError("No eligible documents for calibration.")

    sample_n = min(sample_size, len(eligible))
    sampled = rng.sample(eligible, sample_n)

    window_rows: List[Dict] = []
    chunk_rows: List[Dict] = []
    song_rows: List[Dict] = []

    per_song_window_sizes: List[int] = []
    per_song_final_chunk_sizes: List[int] = []

    print("\n=== Calibration Start ===")
    print(f"sample_size={sample_n}, max_window_size={max_window_size}, pass_threshold={pass_threshold:.3f}")

    for idx, (doc_id, tokens) in enumerate(sampled, start=1):
        one_window_rows, min_window_size = evaluate_window_size_for_doc(
            backend=backend,
            doc_id=doc_id,
            tokens=tokens,
            max_window_size=max_window_size,
            pass_threshold=pass_threshold,
            k=k,
        )
        window_rows.extend(one_window_rows)

        min_chunk_size = None
        final_chunk_size = None

        if min_window_size is not None:
            one_chunk_rows, min_chunk_size, final_chunk_size = evaluate_chunk_size_for_doc(
                backend=backend,
                doc_id=doc_id,
                tokens=tokens,
                window_size=min_window_size,
                pass_threshold=pass_threshold,
                k=k,
            )
            chunk_rows.extend(one_chunk_rows)

        status = "PASS"
        if min_window_size is None:
            status = "FAIL_WINDOW"
        elif min_chunk_size is None:
            status = "FAIL_CHUNK"

        print(
            f"[{idx:3d}/{sample_n:3d}] "
            f"{status} | "
            f"doc_id={doc_id} | tokens={len(tokens)} | "
            f"min_window={min_window_size} | "
            f"min_chunk={min_chunk_size} | "
            f"final_chunk={final_chunk_size}"
        )

        song_rows.append({
            "doc_id": doc_id,
            "token_len": len(tokens),
            "min_window_size": min_window_size,
            "min_chunk_size_that_passes": min_chunk_size,
            "final_chunk_size": final_chunk_size,
        })

        if min_window_size is not None:
            per_song_window_sizes.append(min_window_size)

        if final_chunk_size is not None:
            per_song_final_chunk_sizes.append(final_chunk_size)

    if not per_song_window_sizes:
        raise ValueError("No song passed window calibration up to max_window_size.")

    global_window_size = int(math.ceil(np.quantile(per_song_window_sizes, aggregation_quantile)))

    if per_song_final_chunk_sizes:
        global_chunk_size = int(math.ceil(np.quantile(per_song_final_chunk_sizes, aggregation_quantile)))
    else:
        global_chunk_size = 1

    print("\n=== Calibration Aggregate Summary ===")
    print(
        f"window success songs: {len(per_song_window_sizes)} / {sample_n}"
    )
    print(
        f"chunk success songs:  {len(per_song_final_chunk_sizes)} / {sample_n}"
    )

    print(
        f"window_size stats | "
        f"mean={float(np.mean(per_song_window_sizes)):.3f}, "
        f"median={float(np.median(per_song_window_sizes)):.3f}, "
        f"q{int(aggregation_quantile * 100)}={float(np.quantile(per_song_window_sizes, aggregation_quantile)):.3f}"
    )

    if per_song_final_chunk_sizes:
        print(
            f"final_chunk stats | "
            f"mean={float(np.mean(per_song_final_chunk_sizes)):.3f}, "
            f"median={float(np.median(per_song_final_chunk_sizes)):.3f}, "
            f"q{int(aggregation_quantile * 100)}={float(np.quantile(per_song_final_chunk_sizes, aggregation_quantile)):.3f}"
        )
    else:
        print("final_chunk stats | no successful songs")

    print(f"global_window_size = {global_window_size}")
    print(f"global_chunk_size  = {global_chunk_size}")

    out_dir = Path(output_dir)

    _write_csv(
        out_dir / "window_calibration_details.csv",
        window_rows,
        ["doc_id", "window_size", "num_queries", "avg_top1", "avg_mrr", "passed"],
    )

    _write_csv(
        out_dir / "chunk_calibration_details.csv",
        chunk_rows,
        ["doc_id", "window_size", "chunk_size", "num_queries", "avg_top1", "avg_mrr", "passed", "final_chunk_size_candidate"],
    )

    _write_csv(
        out_dir / "song_level_summary.csv",
        song_rows,
        ["doc_id", "token_len", "min_window_size", "min_chunk_size_that_passes", "final_chunk_size"],
    )

    summary = {
        "sample_size_requested": sample_size,
        "sample_size_used": sample_n,
        "max_window_size": max_window_size,
        "pass_threshold": pass_threshold,
        "aggregation_quantile": aggregation_quantile,
        "num_window_success_songs": len(per_song_window_sizes),
        "num_chunk_success_songs": len(per_song_final_chunk_sizes),
        "global_window_size": global_window_size,
        "global_chunk_size": global_chunk_size,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "calibration_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    return summary