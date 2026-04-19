import csv
from pathlib import Path


TRIAL_CSV_COLUMNS = [
    "p",
    "trial_index",
    "tokens_A",
    "tokens_B",
    "query_A",
    "query_B",
    "single_hit_A",
    "single_hit_B",
    "single_mrr_A",
    "single_mrr_B",
    "single_rank_A",
    "single_rank_B",
    "single_hit",
    "single_mrr",
    "dual_hit",
    "dual_mrr",
    "dual_gain",
    "online_tti",
    "contig_hit",
    "contig_mrr",
    "contig_tti",
    "oracle_hit",
    "oracle_mrr",
    "oracle_tti",
]


def save_trial_csv(path, data, append=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = path.exists()
    mode = "a" if append else "w"

    with open(path, mode, newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        if (not append) or (not file_exists):
            writer.writerow(TRIAL_CSV_COLUMNS)

        writer.writerow([
            data["p"],
            data["trial_index"],
            " ".join(data["tokens_A"]),
            " ".join(data["tokens_B"]),
            " ".join(data["query_A"]),
            " ".join(data["query_B"]),
            data["single_hit_A"],
            data["single_hit_B"],
            data["single_mrr_A"],
            data["single_mrr_B"],
            data["single_rank_A"],
            data["single_rank_B"],
            data["single_hit"],
            data["single_mrr"],
            data["dual_hit"],
            data["dual_mrr"],
            data["dual_gain"],
            data["online_tti"],
            data["contig_hit"],
            data["contig_mrr"],
            data["contig_tti"],
            data["oracle_hit"],
            data["oracle_mrr"],
            data["oracle_tti"],
        ])