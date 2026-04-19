from __future__ import annotations

import math

from mir.baselines.contiguous_bruteforce import brute_force_split
from mir.baselines.oracle_bruteforce import oracle_bruteforce_partition
from mir.evaluation.metrics import best_dual_alignment_metrics
from mir.streaming.query_builder import (
    SlidingDualQueryBuilder,
    window_tokens_from_chunks,
)


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def compute_dual_gain(single_scores, dual_scores, epsilon=1e-8):
    sA, sB = single_scores
    dA, dB = dual_scores

    M = max(sA, sB, dA, dB) + epsilon

    CS_single = M - (sA + sB) / 2 + epsilon
    CS_dual = M - (dA + dB) / 2 + epsilon

    return sigmoid((CS_single / CS_dual) - 1)


def _target_adjusted_single_rank(ranked_docs, *, target_doc_id, paired_doc_id, k):
    effective_rank = 0

    for r in ranked_docs[: k + 1]:
        if r.doc_id == paired_doc_id:
            continue

        effective_rank += 1
        if r.doc_id == target_doc_id:
            return effective_rank

    return None


def _single_mixed_metrics(backend, window_chunks, docA_id, docB_id, k):
    mixed_tokens = window_tokens_from_chunks(window_chunks)
    res_single = backend.get_top_k(mixed_tokens, k + 1)

    rankA_single = _target_adjusted_single_rank(
        res_single,
        target_doc_id=docA_id,
        paired_doc_id=docB_id,
        k=k,
    )
    rankB_single = _target_adjusted_single_rank(
        res_single,
        target_doc_id=docB_id,
        paired_doc_id=docA_id,
        k=k,
    )

    hitA_single = 1.0 if (rankA_single is not None and rankA_single <= k) else 0.0
    hitB_single = 1.0 if (rankB_single is not None and rankB_single <= k) else 0.0

    rrA_single = (
        1.0 / float(rankA_single)
        if (rankA_single is not None and rankA_single <= k)
        else 0.0
    )
    rrB_single = (
        1.0 / float(rankB_single)
        if (rankB_single is not None and rankB_single <= k)
        else 0.0
    )

    single_hit = 0.5 * (hitA_single + hitB_single)
    single_mrr = 0.5 * (rrA_single + rrB_single)

    return {
        "mixed_tokens": mixed_tokens,
        "results": res_single,
        "single_hit_A": hitA_single,
        "single_hit_B": hitB_single,
        "single_mrr_A": rrA_single,
        "single_mrr_B": rrB_single,
        "single_rank_A": rankA_single,
        "single_rank_B": rankB_single,
        "single_hit": single_hit,
        "single_mrr": single_mrr,
    }


def _run_prefix_bruteforce_trial(
    *,
    backend,
    stream_chunks,
    docA_id,
    docB_id,
    window_size,
    k,
    method,
    oracle_max_n=None,
    retrieve_every=1,
    collect_curve=False,
):
    retrieve_every = max(1, int(retrieve_every))

    def solve_window(window_chunks):
        if method == "oracle" and oracle_max_n is not None:
            window_chunks = window_chunks[-oracle_max_n:]

        if method == "contiguous":
            return brute_force_split(
                backend=backend,
                window_chunks=window_chunks,
                docA_id=docA_id,
                docB_id=docB_id,
                top_k=k,
            )

        return oracle_bruteforce_partition(
            backend=backend,
            window_chunks=window_chunks,
            docA_id=docA_id,
            docB_id=docB_id,
            top_k=k,
        )

    total_steps = len(stream_chunks)
    tti = None
    checkpoint_history = []
    final_payload = None

    for end_t in range(1, total_steps + 1):
        if collect_curve:
            should_retrieve = (
                end_t == total_steps or
                end_t % retrieve_every == 0
            )
        else:
            should_retrieve = (
                end_t == total_steps or
                (tti is None and end_t % retrieve_every == 0)
            )
        if not should_retrieve:
            continue

        current_window = stream_chunks[max(0, end_t - window_size):end_t]
        payload = solve_window(current_window)

        best_hit1 = best_dual_alignment_metrics(
            payload["resultsA"],
            payload["resultsB"],
            docA_id=docA_id,
            docB_id=docB_id,
            k=1,
        )

        checkpoint_history.append({
            "step": end_t,
            "hit": payload["hit"],
            "hit_at1": best_hit1["hit"],
            "mrr": payload["mrr"],
        })

        if tti is None and payload["hit"] == 1.0:
            tti = end_t
            if not collect_curve:
                break

    final_window = stream_chunks[max(0, total_steps - window_size):total_steps]
    final_payload = solve_window(final_window)

    return {
        "query_A": final_payload["query_A"],
        "query_B": final_payload["query_B"],
        "hit": final_payload["hit"],
        "mrr": final_payload["mrr"],
        "tti": tti,
        "best_alignment": final_payload["alignment"],
        "checkpoint_history": checkpoint_history,
    }


def run_contiguous_bruteforce_trial(
    *,
    backend,
    stream_chunks,
    docA_id,
    docB_id,
    window_size,
    k=10,
    retrieve_every=1,
    collect_curve=False,
):
    return _run_prefix_bruteforce_trial(
        backend=backend,
        stream_chunks=stream_chunks,
        docA_id=docA_id,
        docB_id=docB_id,
        window_size=window_size,
        k=k,
        method="contiguous",
        retrieve_every=retrieve_every,
        collect_curve=collect_curve,
    )


def run_oracle_bruteforce_trial(
    *,
    backend,
    stream_chunks,
    docA_id,
    docB_id,
    window_size,
    oracle_max_n=10,
    k=10,
    retrieve_every=1,
    collect_curve=False,
):
    return _run_prefix_bruteforce_trial(
        backend=backend,
        stream_chunks=stream_chunks,
        docA_id=docA_id,
        docB_id=docB_id,
        window_size=window_size,
        k=k,
        method="oracle",
        oracle_max_n=oracle_max_n,
        retrieve_every=retrieve_every,
        collect_curve=collect_curve,
    )


def run_trial(
    backend,
    tokens,
    gt_labels,
    docA_id,
    docB_id,
    separator,
    stream_chunks,
    k=10,
    retrieve_every=1,
    collect_curve=False,
):
    retrieve_every = max(1, int(retrieve_every))

    chunk_assignments = []
    query_builder = SlidingDualQueryBuilder(separator.window_size)

    final_query_A = []
    final_query_B = []
    cumulative_query_A = []
    cumulative_query_B = []
    final_best = None
    final_window = []
    tti = None
    total_steps = len(stream_chunks)
    checkpoint_history = []

    for step, chunk in enumerate(stream_chunks, start=1):
        a = separator.update_chunk(chunk)
        pA = separator.last_pA
        pB = separator.last_pB

        chunk_assignments.append(a)
        query_builder.push(chunk, pA, pB)

        if a == "A":
            cumulative_query_A.extend(chunk)
        else:
            cumulative_query_B.extend(chunk)

        if collect_curve:
            should_retrieve = (
                step == total_steps or
                step % retrieve_every == 0
            )
        else:
            should_retrieve = (
                step == total_steps or
                (tti is None and step % retrieve_every == 0)
            )
        if not should_retrieve:
            continue

        query_A, query_B = query_builder.get_queries()
        resA = backend.get_top_k(query_A, k)
        resB = backend.get_top_k(query_B, k)
        best_now = best_dual_alignment_metrics(
            resA,
            resB,
            docA_id=docA_id,
            docB_id=docB_id,
            k=k,
        )
        best_now_hit1 = best_dual_alignment_metrics(
            resA,
            resB,
            docA_id=docA_id,
            docB_id=docB_id,
            k=1,
        )

        current_window = query_builder.get_window_chunks()
        single_metrics_now = _single_mixed_metrics(
            backend,
            current_window,
            docA_id,
            docB_id,
            k,
        )
        single_joint_hit_now = 1.0 if (
            single_metrics_now["single_hit_A"] == 1.0 and
            single_metrics_now["single_hit_B"] == 1.0
        ) else 0.0

        single_metrics_now_hit2 = _single_mixed_metrics(
            backend,
            current_window,
            docA_id,
            docB_id,
            2,
        )
        single_joint_hit_now_hit2 = 1.0 if (
            single_metrics_now_hit2["single_hit_A"] == 1.0 and
            single_metrics_now_hit2["single_hit_B"] == 1.0
        ) else 0.0

        checkpoint_history.append({
            "step": step,
            "online_hit": best_now["hit"],
            "online_hit_at1": best_now_hit1["hit"],
            "online_mrr": best_now["mrr"],
            "single_joint_hit": single_joint_hit_now,
            "single_joint_hit_at2": single_joint_hit_now_hit2,
            "single_hit_A": single_metrics_now["single_hit_A"],
            "single_hit_B": single_metrics_now["single_hit_B"],
        })

        if tti is None and best_now["hit"] == 1.0:
            tti = step

        if step == total_steps:
            final_query_A = query_A
            final_query_B = query_B
            final_best = best_now
            final_window = current_window

    if final_best is None:
        raise ValueError("stream_chunks must not be empty.")

    single_metrics = _single_mixed_metrics(
        backend,
        final_window,
        docA_id,
        docB_id,
        k,
    )

    best_resA = final_best["aligned_resultsA"]
    best_resB = final_best["aligned_resultsB"]

    sA = single_metrics["single_mrr_A"]
    sB = single_metrics["single_mrr_B"]

    dA = 0.0
    for i, r in enumerate(best_resA[:k]):
        if r.doc_id == docA_id:
            dA = 1.0 / float(i + 1)
            break

    dB = 0.0
    for i, r in enumerate(best_resB[:k]):
        if r.doc_id == docB_id:
            dB = 1.0 / float(i + 1)
            break

    dual_gain = compute_dual_gain((sA, sB), (dA, dB))

    return {
        "query_A": cumulative_query_A,
        "query_B": cumulative_query_B,
        "final_window_query_A": final_query_A,
        "final_window_query_B": final_query_B,
        "pred_chunk_labels": chunk_assignments,
        "best_alignment": final_best["alignment"],
        "single_hit_A": single_metrics["single_hit_A"],
        "single_hit_B": single_metrics["single_hit_B"],
        "single_mrr_A": single_metrics["single_mrr_A"],
        "single_mrr_B": single_metrics["single_mrr_B"],
        "single_rank_A": single_metrics["single_rank_A"],
        "single_rank_B": single_metrics["single_rank_B"],
        "single_hit": single_metrics["single_hit"],
        "single_mrr": single_metrics["single_mrr"],
        "dual_hit": final_best["hit"],
        "dual_mrr": final_best["mrr"],
        "dual_gain": dual_gain,
        "tti": tti,
        "checkpoint_history": checkpoint_history,
    }
