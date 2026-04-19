from __future__ import annotations

import sys
import csv
from pathlib import Path
import random
from collections import defaultdict

# make src importable
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mir.config import load_config
from mir.utils.seed import set_global_seed
from mir.data.loaders import load_corpus
from mir.data.preprocess import preprocess_document, default_stopwords
from mir.retrieval.bm25_inmemory import InMemoryBM25Backend
from mir.streaming.stream_generator import (
    generate_stream_trial,
    sample_fixed_component_chunks,
)
from mir.streaming.online_separator import OnlineSeparator
from mir.streaming.query_builder import window_tokens_from_chunks
from mir.evaluation.runner import (
    run_trial,
    run_contiguous_bruteforce_trial,
    run_oracle_bruteforce_trial,
)
from mir.evaluation.metrics import best_dual_alignment_metrics
from mir.evaluation.trial_logger import save_trial_csv
from mir.evaluation.plots import plot_dual_gain_by_trial
from mir.evaluation.calibration import calibrate_global_window_and_chunk
from mir.evaluation.report_outputs import (
    ensure_results_dirs,
    save_experimental_setup_summary,
    save_main_method_comparison_table,
    save_stability_table,
    save_gap_to_upper_bound_table,
    save_per_step_curve_csv,
    plot_per_step_hit_curve,
    plot_tti_cdf,
    plot_final_success_vs_p,
    plot_stability_bars,
    save_runtime_scaling_outputs,
)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


REPORT_SWEEP_P_VALUES = [0.5, 0.7]
REPORT_SWEEP_WINDOW_SIZES = [10, 20, 30]
REPORT_SWEEP_STICKINESS = [0.45, 0.55, 0.65]
REPORT_SWEEP_CHUNK_SIZES = [2, 5]
REPORT_SWEEP_STOPWORD_OPTIONS = [False, True]
REPORT_SWEEP_TRIALS_PER_SETTING = 20
REPORT_CASES_PER_GROUP = 2


def _mean_ignore_none(values):
    vals = [v for v in values if v is not None]
    return (sum(vals) / len(vals)) if vals else None



def _mean_success_rank(values):
    vals = [v for v in values if v is not None]
    return (sum(vals) / len(vals)) if vals else None



def _mean_curve(curves):
    if not curves:
        return []
    length = len(curves[0])
    return [
        sum(curve[idx] for curve in curves) / float(len(curves))
        for idx in range(length)
    ]



def _fmt_float(value, digits=3):
    if value is None:
        return "NA"
    return f"{value:.{digits}f}"



def _preview_tokens(tokens, max_tokens=12):
    if not tokens:
        return "(empty)"
    preview = " ".join(tokens[:max_tokens])
    if len(tokens) > max_tokens:
        preview += " ..."
    return preview



def _rank_of_doc(ranked_docs, target_doc_id, k):
    for i, ranked in enumerate(ranked_docs[:k], start=1):
        if ranked.doc_id == target_doc_id:
            return i
    return None



def _token_stopword_ratio(tokens, stopwords):
    if not tokens:
        return None
    return sum(1 for token in tokens if token in stopwords) / float(len(tokens))



def _unique_token_ratio(tokens):
    if not tokens:
        return None
    return len(set(tokens)) / float(len(tokens))



def _shared_unique_ratio(tokens_a, tokens_b):
    set_a = set(tokens_a)
    set_b = set(tokens_b)
    if not set_a or not set_b:
        return None
    return len(set_a & set_b) / float(min(len(set_a), len(set_b)))



def _prepare_backend_bundle(docs, *, remove_stopword_tokens, stopwords):
    doc_tokens = [
        preprocess_document(
            d,
            lowercase=True,
            stopwords=stopwords,
            remove_stopword_tokens=remove_stopword_tokens,
        )
        for d in docs
    ]
    doc_ids = [d.doc_id for d in docs]
    doc_token_map = {doc_id: toks for doc_id, toks in zip(doc_ids, doc_tokens)}

    backend = InMemoryBM25Backend()
    backend.build(doc_ids, doc_tokens)

    return {
        "backend": backend,
        "doc_ids": doc_ids,
        "doc_token_map": doc_token_map,
    }



def _build_trial_analysis(*, backend, trial, result, window_size, p, k, stopwords):
    final_window_chunks = trial["stream_chunks"][-window_size:]
    final_window_tokens = window_tokens_from_chunks(final_window_chunks)

    online_resA = backend.get_top_k(result["final_window_query_A"], k)
    online_resB = backend.get_top_k(result["final_window_query_B"], k)
    online_best = best_dual_alignment_metrics(
        online_resA,
        online_resB,
        docA_id=trial["docA_id"],
        docB_id=trial["docB_id"],
        k=k,
    )

    online_rank_A = _rank_of_doc(
        online_best["aligned_resultsA"],
        trial["docA_id"],
        k,
    )
    online_rank_B = _rank_of_doc(
        online_best["aligned_resultsB"],
        trial["docB_id"],
        k,
    )

    if result["tti"] is None:
        status = "never_success"
    elif result["dual_hit"] == 1.0:
        status = "stable_success"
    else:
        status = "transient_success"

    if p > 0.5:
        majority_label = "A"
        minority_label = "B"
    elif p < 0.5:
        majority_label = "B"
        minority_label = "A"
    else:
        majority_label = None
        minority_label = None

    analysis = {
        "p": p,
        "status": status,
        "docA_id": trial["docA_id"],
        "docB_id": trial["docB_id"],
        "tti": result["tti"],
        "final_dual_hit": result["dual_hit"],
        "single_hit": result["single_hit"],
        "single_rank_A": result["single_rank_A"],
        "single_rank_B": result["single_rank_B"],
        "online_rank_A": online_rank_A,
        "online_rank_B": online_rank_B,
        "single_joint_hit": 1.0 if (result["single_hit_A"] == 1.0 and result["single_hit_B"] == 1.0) else 0.0,
        "mixed_window_stopword_ratio": _token_stopword_ratio(final_window_tokens, stopwords),
        "mixed_window_unique_ratio": _unique_token_ratio(final_window_tokens),
        "query_A_stopword_ratio": _token_stopword_ratio(result["final_window_query_A"], stopwords),
        "query_B_stopword_ratio": _token_stopword_ratio(result["final_window_query_B"], stopwords),
        "query_A_unique_ratio": _unique_token_ratio(result["final_window_query_A"]),
        "query_B_unique_ratio": _unique_token_ratio(result["final_window_query_B"]),
        "query_shared_unique_ratio": _shared_unique_ratio(
            result["final_window_query_A"],
            result["final_window_query_B"],
        ),
        "final_query_A_preview": _preview_tokens(result["final_window_query_A"]),
        "final_query_B_preview": _preview_tokens(result["final_window_query_B"]),
    }

    if majority_label is None:
        analysis.update({
            "majority_label": None,
            "minority_label": None,
            "single_majority_rank": None,
            "single_minority_rank": None,
            "online_majority_rank": None,
            "online_minority_rank": None,
            "single_majority_hit": None,
            "single_minority_hit": None,
            "online_majority_hit": None,
            "online_minority_hit": None,
        })
    elif majority_label == "A":
        analysis.update({
            "majority_label": "A",
            "minority_label": "B",
            "single_majority_rank": result["single_rank_A"],
            "single_minority_rank": result["single_rank_B"],
            "online_majority_rank": online_rank_A,
            "online_minority_rank": online_rank_B,
            "single_majority_hit": result["single_hit_A"],
            "single_minority_hit": result["single_hit_B"],
            "online_majority_hit": 1.0 if online_rank_A is not None and online_rank_A <= k else 0.0,
            "online_minority_hit": 1.0 if online_rank_B is not None and online_rank_B <= k else 0.0,
        })
    else:
        analysis.update({
            "majority_label": "B",
            "minority_label": "A",
            "single_majority_rank": result["single_rank_B"],
            "single_minority_rank": result["single_rank_A"],
            "online_majority_rank": online_rank_B,
            "online_minority_rank": online_rank_A,
            "single_majority_hit": result["single_hit_B"],
            "single_minority_hit": result["single_hit_A"],
            "online_majority_hit": 1.0 if online_rank_B is not None and online_rank_B <= k else 0.0,
            "online_minority_hit": 1.0 if online_rank_A is not None and online_rank_A <= k else 0.0,
        })

    return analysis



def _print_case_study_section(trial_analyses):
    print("\n=== Report Data A: Representative Trial Case Studies ===")
    groups = [
        ("stable_success", "stable success"),
        ("transient_success", "first hit but final fail"),
        ("never_success", "never reached dual success"),
    ]

    for group_key, label in groups:
        selected = [row for row in trial_analyses if row["status"] == group_key][:REPORT_CASES_PER_GROUP]
        print(f"\n[{label}] n_selected={len(selected)}")
        if not selected:
            print("  no cases")
            continue

        for idx, row in enumerate(selected, start=1):
            print(
                f"  case {idx} | p={row['p']} | tti={row['tti']} | final_dual_hit={row['final_dual_hit']} "
                f"| docs=({row['docA_id']} vs {row['docB_id']})"
            )
            print(
                f"    single ranks A/B=({row['single_rank_A']}, {row['single_rank_B']}) "
                f"| online ranks A/B=({row['online_rank_A']}, {row['online_rank_B']})"
            )
            print(f"    final query_A: {row['final_query_A_preview']}")
            print(f"    final query_B: {row['final_query_B_preview']}")



def _print_majority_minority_rank_section(trial_analyses):
    print("\n=== Report Data B: Majority/Minority Rank Statistics ===")

    analyses_by_p = defaultdict(list)
    for row in trial_analyses:
        analyses_by_p[row["p"]].append(row)

    for p in sorted(analyses_by_p):
        rows = analyses_by_p[p]
        print(f"\np={p}")

        if rows and rows[0]["majority_label"] is None:
            single_hit_A = sum(r["single_rank_A"] is not None for r in rows) / len(rows)
            single_hit_B = sum(r["single_rank_B"] is not None for r in rows) / len(rows)
            online_hit_A = sum(r["online_rank_A"] is not None for r in rows) / len(rows)
            online_hit_B = sum(r["online_rank_B"] is not None for r in rows) / len(rows)

            print(
                "  balanced split | "
                f"single A hit@10={_fmt_float(single_hit_A)} rank={_fmt_float(_mean_success_rank([r['single_rank_A'] for r in rows]))} | "
                f"single B hit@10={_fmt_float(single_hit_B)} rank={_fmt_float(_mean_success_rank([r['single_rank_B'] for r in rows]))}"
            )
            print(
                "  balanced split | "
                f"online A hit@10={_fmt_float(online_hit_A)} rank={_fmt_float(_mean_success_rank([r['online_rank_A'] for r in rows]))} | "
                f"online B hit@10={_fmt_float(online_hit_B)} rank={_fmt_float(_mean_success_rank([r['online_rank_B'] for r in rows]))}"
            )
            continue

        print(
            f"  single mixed | majority hit@10={_fmt_float(sum(r['single_majority_hit'] for r in rows) / len(rows))} "
            f"rank={_fmt_float(_mean_success_rank([r['single_majority_rank'] for r in rows]))} | "
            f"minority hit@10={_fmt_float(sum(r['single_minority_hit'] for r in rows) / len(rows))} "
            f"rank={_fmt_float(_mean_success_rank([r['single_minority_rank'] for r in rows]))}"
        )
        print(
            f"  online dual  | majority hit@10={_fmt_float(sum(r['online_majority_hit'] for r in rows) / len(rows))} "
            f"rank={_fmt_float(_mean_success_rank([r['online_majority_rank'] for r in rows]))} | "
            f"minority hit@10={_fmt_float(sum(r['online_minority_hit'] for r in rows) / len(rows))} "
            f"rank={_fmt_float(_mean_success_rank([r['online_minority_rank'] for r in rows]))}"
        )



def _print_token_quality_section(trial_analyses):
    print("\n=== Report Data C: Token Quality Summary ===")

    grouped = defaultdict(list)
    for row in trial_analyses:
        grouped[(row["p"], row["status"])].append(row)

    for p in sorted({row["p"] for row in trial_analyses}):
        print(f"\np={p}")
        for status in ["stable_success", "transient_success", "never_success"]:
            rows = grouped.get((p, status), [])
            print(
                f"  {status} | n={len(rows)} | "
                f"mixed_stop={_fmt_float(_mean_ignore_none([r['mixed_window_stopword_ratio'] for r in rows]))} | "
                f"mixed_unique={_fmt_float(_mean_ignore_none([r['mixed_window_unique_ratio'] for r in rows]))} | "
                f"queryA_stop={_fmt_float(_mean_ignore_none([r['query_A_stopword_ratio'] for r in rows]))} | "
                f"queryB_stop={_fmt_float(_mean_ignore_none([r['query_B_stopword_ratio'] for r in rows]))} | "
                f"query_overlap={_fmt_float(_mean_ignore_none([r['query_shared_unique_ratio'] for r in rows]))}"
            )



def _sample_trial_for_setting(*, rng, doc_ids, doc_token_map, p, chunk_size):
    success = False
    while not success:
        docA_id = rng.choice(doc_ids)
        docB_id = rng.choice(doc_ids)
        if docA_id == docB_id:
            continue

        tokensA = doc_token_map[docA_id]
        tokensB = doc_token_map[docB_id]

        num_A_chunks = int(120 * p)
        num_B_chunks = 120 - num_A_chunks

        try:
            base_rng = random.Random(rng.randint(0, 10000))
            fixed_chunks_A = sample_fixed_component_chunks(tokensA, num_A_chunks, chunk_size, base_rng)
            fixed_chunks_B = sample_fixed_component_chunks(tokensB, num_B_chunks, chunk_size, base_rng)
            success = True
        except ValueError:
            continue

    return generate_stream_trial(
        docA_id=docA_id,
        docB_id=docB_id,
        docA_tokens=tokensA,
        docB_tokens=tokensB,
        T=120,
        p=p,
        seed=rng.randint(0, 10000),
        chunk_size=chunk_size,
        fixed_chunks_A=fixed_chunks_A,
        fixed_chunks_B=fixed_chunks_B,
    )



def _run_report_parameter_sweep(*, docs, stopwords, k, retrieve_every, seed):
    print("\n=== Report Data D: Compact Parameter Sweep (online only) ===")
    print(
        "grid | "
        f"p={REPORT_SWEEP_P_VALUES} | window={REPORT_SWEEP_WINDOW_SIZES} | "
        f"stickiness={REPORT_SWEEP_STICKINESS} | chunk={REPORT_SWEEP_CHUNK_SIZES} | "
        f"remove_stopwords={REPORT_SWEEP_STOPWORD_OPTIONS} | "
        f"trials_per_setting={REPORT_SWEEP_TRIALS_PER_SETTING}"
    )

    backend_cache = {}
    sweep_rows = []

    for remove_stopwords in REPORT_SWEEP_STOPWORD_OPTIONS:
        backend_cache[remove_stopwords] = _prepare_backend_bundle(
            docs,
            remove_stopword_tokens=remove_stopwords,
            stopwords=stopwords,
        )

    setting_index = 0
    total_settings = (
        len(REPORT_SWEEP_P_VALUES)
        * len(REPORT_SWEEP_WINDOW_SIZES)
        * len(REPORT_SWEEP_STICKINESS)
        * len(REPORT_SWEEP_CHUNK_SIZES)
        * len(REPORT_SWEEP_STOPWORD_OPTIONS)
    )

    for p in REPORT_SWEEP_P_VALUES:
        for remove_stopwords in REPORT_SWEEP_STOPWORD_OPTIONS:
            bundle = backend_cache[remove_stopwords]
            backend = bundle["backend"]
            doc_ids = bundle["doc_ids"]
            doc_token_map = bundle["doc_token_map"]

            for chunk_size in REPORT_SWEEP_CHUNK_SIZES:
                for window_size in REPORT_SWEEP_WINDOW_SIZES:
                    for stickiness in REPORT_SWEEP_STICKINESS:
                        setting_index += 1
                        rng = random.Random(
                            seed
                            + int(p * 1000)
                            + chunk_size * 10000
                            + window_size * 100000
                            + int(stickiness * 1000) * 1000000
                            + (1 if remove_stopwords else 0) * 100000000
                        )

                        hits = []
                        ttis = []
                        ever_success = []

                        for _ in range(REPORT_SWEEP_TRIALS_PER_SETTING):
                            trial = _sample_trial_for_setting(
                                rng=rng,
                                doc_ids=doc_ids,
                                doc_token_map=doc_token_map,
                                p=p,
                                chunk_size=chunk_size,
                            )

                            separator = OnlineSeparator(
                                window_size=window_size,
                                stickiness=stickiness,
                                beta=0.5,
                                vocab_size=100000,
                                seed=rng.randint(0, 10_000_000),
                            )

                            result = run_trial(
                                backend=backend,
                                tokens=trial["stream_tokens"],
                                gt_labels=trial["gt_labels"],
                                docA_id=trial["docA_id"],
                                docB_id=trial["docB_id"],
                                separator=separator,
                                stream_chunks=trial["stream_chunks"],
                                k=k,
                                retrieve_every=retrieve_every,
                            )

                            hits.append(result["dual_hit"])
                            ever_success.append(1.0 if result["tti"] is not None else 0.0)
                            if result["tti"] is not None:
                                ttis.append(result["tti"])

                        sweep_rows.append({
                            "p": p,
                            "remove_stopwords": remove_stopwords,
                            "chunk_size": chunk_size,
                            "window_size": window_size,
                            "stickiness": stickiness,
                            "mean_final_hit": sum(hits) / len(hits),
                            "ever_success_rate": sum(ever_success) / len(ever_success),
                            "mean_tti_success_only": _mean_ignore_none(ttis),
                        })

                        print(
                            f"  progress {setting_index}/{total_settings} | p={p} | chunk={chunk_size} | "
                            f"window={window_size} | s={stickiness} | stopwords={remove_stopwords} | "
                            f"final_hit={_fmt_float(sum(hits) / len(hits))} | ever={_fmt_float(sum(ever_success) / len(ever_success))} | "
                            f"tti={_fmt_float(_mean_ignore_none(ttis))}"
                        )

    print("\nBest setting per p (sorted by final_hit desc, ever_success desc, tti asc)")
    for p in REPORT_SWEEP_P_VALUES:
        rows = [row for row in sweep_rows if row["p"] == p]
        rows.sort(
            key=lambda row: (
                row["mean_final_hit"],
                row["ever_success_rate"],
                -(row["mean_tti_success_only"] or 999999),
            ),
            reverse=True,
        )
        best = rows[0]
        print(
            f"  p={p} | chunk={best['chunk_size']} | window={best['window_size']} | s={best['stickiness']} | "
            f"stopwords={best['remove_stopwords']} | final_hit={_fmt_float(best['mean_final_hit'])} | "
            f"ever={_fmt_float(best['ever_success_rate'])} | tti={_fmt_float(best['mean_tti_success_only'])}"
        )

    print("\nTop 10 sweep settings overall")
    sweep_rows.sort(
        key=lambda row: (
            row["mean_final_hit"],
            row["ever_success_rate"],
            -(row["mean_tti_success_only"] or 999999),
        ),
        reverse=True,
    )
    for row in sweep_rows[:10]:
        print(
            f"  p={row['p']} | chunk={row['chunk_size']} | window={row['window_size']} | s={row['stickiness']} | "
            f"stopwords={row['remove_stopwords']} | final_hit={_fmt_float(row['mean_final_hit'])} | "
            f"ever={_fmt_float(row['ever_success_rate'])} | tti={_fmt_float(row['mean_tti_success_only'])}"
        )



def save_method_comparison_table(path, p, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    specs = [
        ("single_bm25", "single_hit", "single_mrr", "single_tti"),
        ("online", "online_hit", "online_mrr", "online_tti"),
        ("contiguous", "contig_hit", "contig_mrr", "contig_tti"),
        ("oracle_bruteforce", "oracle_hit", "oracle_mrr", "oracle_tti"),
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "p",
            "method",
            "mean_hit",
            "mean_mrr",
            "mean_tti_success_only",
            "n_trials",
            "n_tti_success",
        ])

        for method_name, hit_key, mrr_key, tti_key in specs:
            hits = [r[hit_key] for r in rows]
            mrrs = [r[mrr_key] for r in rows]
            ttis = [r[tti_key] for r in rows if r[tti_key] is not None]

            writer.writerow([
                p,
                method_name,
                sum(hits) / len(hits),
                sum(mrrs) / len(mrrs),
                _mean_ignore_none(ttis),
                len(rows),
                len(ttis),
            ])



def main():
    config = load_config("config.yaml")
    set_global_seed(config.evaluation.seed)
    stopwords = default_stopwords(locale="en")

    docs = load_corpus(
        config.data.corpus_path,
        fmt=config.data.format,
        text_field=config.data.text_field,
        id_field=config.data.id_field,
    )

    doc_tokens = [
        preprocess_document(d, lowercase=True, stopwords = stopwords, remove_stopword_tokens=True)
        for d in docs
    ]
    doc_ids = [d.doc_id for d in docs]
    doc_token_map = {doc_id: toks for doc_id, toks in zip(doc_ids, doc_tokens)}

    backend = InMemoryBM25Backend()
    backend.build(doc_ids, doc_tokens)

    if config.calibration.enabled:
        calibration_summary = calibrate_global_window_and_chunk(
            backend=backend,
            doc_ids=doc_ids,
            doc_tokens=doc_tokens,
            sample_size=config.calibration.sample_size,
            max_window_size=config.calibration.max_window_size,
            pass_threshold=config.calibration.pass_threshold,
            k=config.retrieval.top_k,
            seed=config.evaluation.seed,
            aggregation_quantile=config.calibration.aggregation_quantile,
            output_dir=config.calibration.output_dir,
        )

        window_size = calibration_summary["global_window_size"]
        chunk_size = calibration_summary["global_chunk_size"]

        print("\n=== Calibration Summary ===")
        print(f"global window_size = {window_size}")
        print(f"global chunk_size  = {chunk_size}")
    else:
        chunk_size = config.streaming.chunk_size
        window_size = config.streaming.window_size

    top_k = config.retrieval.top_k
    stream_length = 120
    p_values = [0.5, 0.6, 0.7]
    retrieve_every = 3
    oracle_max_n = 10
    total_trials = 800
    shuffle_repeats = 8
    stickiness = 0.55
    num_base_windows = total_trials // shuffle_repeats
    run_compact_sweep = False

    results_root = PROJECT_ROOT / "outputs" / f"results_w_{window_size}_c_{chunk_size}"
    results_dirs = ensure_results_dirs(results_root)
    print(f"\nSaving report artifacts under: {results_root}")

    save_experimental_setup_summary(
        results_dirs["tables"] / "experimental_setup_summary.csv",
        proposal_setup={
            "Corpus": config.data.corpus_path,
            "Number of trials per p": "not specified in proposal",
            "p values": "[0.5, 0.6, 0.7]",
            "T": stream_length,
            "chunk size": 2,
            "window size W": "tune / proposal-dependent",
            "stickiness s": "tune / proposal-dependent",
            "retrieve_every": "every step or every r steps",
            "top-k": top_k,
            "oracle max n": 10,
            "stopword filtering": "planned (pure-stopword bigram filtering)",
        },
        actual_setup={
            "Corpus": config.data.corpus_path,
            "Number of trials per p": total_trials,
            "p values": str(p_values),
            "T": stream_length,
            "chunk size": chunk_size,
            "window size W": window_size,
            "stickiness s": stickiness,
            "retrieve_every": retrieve_every,
            "top-k": top_k,
            "oracle max n": oracle_max_n,
            "stopword filtering": True,
        },
    )

    rng = random.Random(29)
    trial_analyses = []
    comparison_rows_by_p = {}
    curve_store_by_p = {}
    runtime_reference_trial = None

    for p in p_values:
        print(f"\nRunning p={p}")

        p_trial_counter = 0
        trial_csv_path = results_dirs["trial_logs"] / f"trials_p_{p}.csv"
        comparison_rows = []
        curve_store_by_p[p] = {
            "steps": None,
            "single_mixed_hit2": [],
            "online_hit1": [],
            "contiguous_hit1": [],
            "oracle_hit1": [],
        }

        if trial_csv_path.exists():
            trial_csv_path.unlink()

        for base_window_index in range(num_base_windows):
            success = False
            while not success:
                docA_id = rng.choice(doc_ids)
                docB_id = rng.choice(doc_ids)
                if docA_id == docB_id:
                    continue

                tokensA = doc_token_map[docA_id]
                tokensB = doc_token_map[docB_id]

                num_A_chunks = int(stream_length * p)
                num_B_chunks = stream_length - num_A_chunks

                try:
                    base_rng = random.Random(rng.randint(0, 10000))

                    fixed_chunks_A = sample_fixed_component_chunks(
                        tokensA,
                        num_A_chunks,
                        chunk_size,
                        base_rng,
                    )
                    fixed_chunks_B = sample_fixed_component_chunks(
                        tokensB,
                        num_B_chunks,
                        chunk_size,
                        base_rng,
                    )
                    success = True
                except ValueError:
                    continue

            for shuffle_index in range(shuffle_repeats):
                trial = generate_stream_trial(
                    docA_id=docA_id,
                    docB_id=docB_id,
                    docA_tokens=tokensA,
                    docB_tokens=tokensB,
                    T=stream_length,
                    p=p,
                    seed=rng.randint(0, 10000),
                    chunk_size=chunk_size,
                    fixed_chunks_A=fixed_chunks_A,
                    fixed_chunks_B=fixed_chunks_B,
                )

                if runtime_reference_trial is None:
                    runtime_reference_trial = trial

                separator = OnlineSeparator(
                    window_size=window_size,
                    stickiness=stickiness,
                    beta=0.5,
                    vocab_size=100000,
                    seed=rng.randint(0, 10_000_000),
                )

                result = run_trial(
                    backend=backend,
                    tokens=trial["stream_tokens"],
                    gt_labels=trial["gt_labels"],
                    docA_id=trial["docA_id"],
                    docB_id=trial["docB_id"],
                    separator=separator,
                    stream_chunks=trial["stream_chunks"],
                    k=top_k,
                    retrieve_every=retrieve_every,
                    collect_curve=True,
                )

                contig_result = run_contiguous_bruteforce_trial(
                    backend=backend,
                    stream_chunks=trial["stream_chunks"],
                    docA_id=trial["docA_id"],
                    docB_id=trial["docB_id"],
                    window_size=window_size,
                    k=top_k,
                    retrieve_every=retrieve_every,
                    collect_curve=True,
                )

                oracle_result = run_oracle_bruteforce_trial(
                    backend=backend,
                    stream_chunks=trial["stream_chunks"],
                    docA_id=trial["docA_id"],
                    docB_id=trial["docB_id"],
                    window_size=window_size,
                    oracle_max_n=oracle_max_n,
                    k=top_k,
                    retrieve_every=retrieve_every,
                    collect_curve=True,
                )
                
                csv_data = {
                    "p": p,
                    "trial_index": p_trial_counter + 1,
                    "tokens_A": trial["tokens_A"],
                    "tokens_B": trial["tokens_B"],
                    "query_A": result["query_A"],
                    "query_B": result["query_B"],
                    "single_hit_A": result["single_hit_A"],
                    "single_hit_B": result["single_hit_B"],
                    "single_mrr_A": result["single_mrr_A"],
                    "single_mrr_B": result["single_mrr_B"],
                    "single_rank_A": result["single_rank_A"],
                    "single_rank_B": result["single_rank_B"],
                    "single_hit": result["single_hit"],
                    "single_mrr": result["single_mrr"],
                    "dual_hit": result["dual_hit"],
                    "dual_mrr": result["dual_mrr"],
                    "dual_gain": result["dual_gain"],
                    "online_tti": result["tti"],
                    "contig_hit": contig_result["hit"],
                    "contig_mrr": contig_result["mrr"],
                    "contig_tti": contig_result["tti"],
                    "oracle_hit": oracle_result["hit"],
                    "oracle_mrr": oracle_result["mrr"],
                    "oracle_tti": oracle_result["tti"],
                }
                comparison_rows.append({
                    "single_hit": result["single_hit"],
                    "single_mrr": result["single_mrr"],
                    "single_tti": result.get("single_tti"),
                    "single_joint_hit": 1.0 if (
                        result["single_hit_A"] == 1.0 and result["single_hit_B"] == 1.0
                    ) else 0.0,
                    "online_hit": result["dual_hit"],
                    "online_mrr": result["dual_mrr"],
                    "online_tti": result["tti"],
                    "contig_hit": contig_result["hit"],
                    "contig_mrr": contig_result["mrr"],
                    "contig_tti": contig_result["tti"],
                    "oracle_hit": oracle_result["hit"],
                    "oracle_mrr": oracle_result["mrr"],
                    "oracle_tti": oracle_result["tti"],
                })

                save_trial_csv(
                    trial_csv_path,
                    csv_data,
                    append=True,
                )

                online_history = result["checkpoint_history"]
                contig_history = contig_result["checkpoint_history"]
                oracle_history = oracle_result["checkpoint_history"]

                steps = [point["step"] for point in online_history]
                if curve_store_by_p[p]["steps"] is None:
                    curve_store_by_p[p]["steps"] = steps

                if steps != [point["step"] for point in contig_history]:
                    raise ValueError("contiguous checkpoint steps do not match online steps")
                if steps != [point["step"] for point in oracle_history]:
                    raise ValueError("oracle checkpoint steps do not match online steps")

                curve_store_by_p[p]["single_mixed_hit2"].append([
                    point["single_joint_hit_at2"] for point in online_history
                ])
                curve_store_by_p[p]["online_hit1"].append([
                    point["online_hit_at1"] for point in online_history
                ])
                curve_store_by_p[p]["contiguous_hit1"].append([
                    point["hit_at1"] for point in contig_history
                ])
                curve_store_by_p[p]["oracle_hit1"].append([
                    point["hit_at1"] for point in oracle_history
                ])

                trial_analyses.append(
                    _build_trial_analysis(
                        backend=backend,
                        trial=trial,
                        result=result,
                        window_size=window_size,
                        p=p,
                        k=top_k,
                        stopwords=stopwords,
                    )
                )

                p_trial_counter += 1

                if p_trial_counter % 100 == 0:
                    print(f"p={p}: {p_trial_counter} trials completed")

        comparison_rows_by_p[p] = comparison_rows

        plot_dual_gain_by_trial(
            trial_csv_path,
            title=f"Dual Gain by Trial (p={p})",
            save_path=results_dirs["plots"] / f"dual_gain_p_{p}.png",
        )

        save_method_comparison_table(
            results_dirs["tables"] / f"method_comparison_p_{p}.csv",
            p,
            comparison_rows,
        )

        step_series = {
            "Single BM25 (Hit@2)": _mean_curve(curve_store_by_p[p]["single_mixed_hit2"]),
            "Dual BM25 (Hit@1)": _mean_curve(curve_store_by_p[p]["online_hit1"]),
            "Contiguous (Hit@1)": _mean_curve(curve_store_by_p[p]["contiguous_hit1"]),
            "Oracle (Hit@1)": _mean_curve(curve_store_by_p[p]["oracle_hit1"]),
        }

        save_per_step_curve_csv(
            results_dirs["tables"] / f"hit_curve_p_{p}.csv",
            steps=curve_store_by_p[p]["steps"],
            series_by_name=step_series,
        )
        plot_per_step_hit_curve(
            steps=curve_store_by_p[p]["steps"],
            series_by_name=step_series,
            title=f"Mean Hit over time (Single=Hit@2, Dual/Contiguous/Oracle=Hit@1) (p={p})",
            save_path=results_dirs["plots"] / f"hit_curve_p_{p}.png",
        )
        plot_tti_cdf(
            tti_by_name={
                "online": [row["online_tti"] for row in comparison_rows if row["online_tti"] is not None],
                "contiguous": [row["contig_tti"] for row in comparison_rows if row["contig_tti"] is not None],
                "oracle": [row["oracle_tti"] for row in comparison_rows if row["oracle_tti"] is not None],
            },
            title=f"TTI CDF (p={p})",
            save_path=results_dirs["plots"] / f"tti_cdf_p_{p}.png",
        )

    save_main_method_comparison_table(
        results_dirs["tables"] / "main_method_comparison.csv",
        comparison_rows_by_p=comparison_rows_by_p,
    )
    save_stability_table(
        results_dirs["tables"] / "stability_persistence.csv",
        comparison_rows_by_p=comparison_rows_by_p,
    )
    save_gap_to_upper_bound_table(
        results_dirs["tables"] / "gap_to_upper_bound.csv",
        comparison_rows_by_p=comparison_rows_by_p,
    )

    plot_final_success_vs_p(
        comparison_rows_by_p=comparison_rows_by_p,
        save_path=results_dirs["plots"] / "final_success_vs_p.png",
    )
    plot_stability_bars(
        comparison_rows_by_p=comparison_rows_by_p,
        save_path=results_dirs["plots"] / "online_stability_vs_p.png",
    )

    if runtime_reference_trial is not None:
        save_runtime_scaling_outputs(
            backend=backend,
            stream_chunks=runtime_reference_trial["stream_chunks"],
            docA_id=runtime_reference_trial["docA_id"],
            docB_id=runtime_reference_trial["docB_id"],
            top_k=top_k,
            csv_path=results_dirs["tables"] / "runtime_scaling.csv",
            plot_path=results_dirs["plots"] / "runtime_scaling.png",
            repeats=1,
        )

    _print_case_study_section(trial_analyses)
    _print_majority_minority_rank_section(trial_analyses)
    _print_token_quality_section(trial_analyses)

    if run_compact_sweep:
        _run_report_parameter_sweep(
            docs=docs,
            stopwords=stopwords,
            k=top_k,
            retrieve_every=retrieve_every,
            seed=config.evaluation.seed,
        )

    print("\nAll experiments completed.")


if __name__ == "__main__":
    output_log_path = PROJECT_ROOT / "output.txt"
    output_log_path.parent.mkdir(parents=True, exist_ok=True)

    original_stdout = sys.stdout
    original_stderr = sys.stderr

    with open(output_log_path, "w", encoding="utf-8") as log_file:
        sys.stdout = Tee(original_stdout, log_file)
        sys.stderr = Tee(original_stderr, log_file)
        try:
            main()
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout = original_stdout
            sys.stderr = original_stderr
