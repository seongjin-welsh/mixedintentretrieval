# Streaming Mixed-Intent Retrieval with Online Separation and Dual BM25

This repository contains the code and experiment setup for our study on streaming mixed-intent retrieval.

We study a controlled setting where a single query stream is produced by interleaving evidence from two hidden sources (A and B). The main goal is to test whether an online separator can split the stream into two sub-queries and retrieve the correct documents for both components.

Our experiments compare

- BM25 (single mixed query)
- Online separator + dual BM25
- Contiguous brute-force split
- Capped oracle brute-force baseline

A central finding of this project is that naive method is stronger than complicated one. In addition, chunk size and stopword handling strongly affect whether online separation remains stable over time.

---

## Links

- [Overview](#overview)
- [Main Findings](#main-findings)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Running Experiments](#running-experiments)
- [Outputs](#outputs)
- [Key Result Summary](#key-result-summary)
- [Interpretation](#interpretation)
- [Limitations and Future Work](#limitations-and-future-work)
- [Citation](#citation)

---

## Overview

We analyze the following research question

 Given a streaming mixed query composed of interleaved evidence from two hidden sources, can we  
 (1) separate the stream online into two sub-queries, and  
 (2) retrieve the correct document for each component

The repository focuses on a controlled synthetic setting based on lyric documents and short chunked evidence streams. The online method maintains a sliding window and updates soft AB assignments using

- time continuity
- token likelihood

Then it forms two sub-queries and runs dual BM25 retrieval.

In addition to the proposed online method, we also evaluate

- a single mixed BM25 baseline
- a contiguous split brute-force baseline: This method just splits query [n:m].
- a capped oracle brute-force baseline: Due to computation time, we limited the outer iteration k = 10.

---

## Main Findings

### 1) Single mixed BM25 is much stronger than expected
Even without explicit intent separation, a single mixed BM25 query shows very strong final joint retrieval performance.

### 2) Naive brute-force methods are surprisingly strong
The contiguous and oracle-style baselines often outperform the online separator in final metrics, and they also tend to show shorter mean TTI once enough evidence has accumulated.

### 3) The main bottleneck is not whether separation is possible
The main bottleneck is whether the separator can maintain a clean decomposition over time.

In the default setting, the online method often succeeds briefly and then collapses later due to

- assignment drift
- overlapping sub-queries
- noisy evidence accumulation

### 4) Query purity is the key control variable
The online method becomes much more competitive when

- chunk size is reduced
- stopwords are removed

Among all tested settings, the strongest online results come from

- `W = 20`
- `chunk size = 2`
- `stopword filtering = on`

---

## Repository Structure

```bash
.
├── config.yaml
├── scripts
│   └── run_full_experiment.py
├── src
│   └── mir
│       ├── baselines
│       ├── evaluation
│       ├── retrieval
│       ├── streaming
│       └── utils
├── outputs
│   ├── calibration
│   ├── results_w_20_c_5
│   ├── results_w_20_c_2
│   ├── results_w_20_c_5_no_stop_words
│   └── results_w_20_c_2_no_stop_words
├── lyrics_1000.jl
├── config.yaml
└── README.md
```

---

## Installation

The code is written in Python 3.

### Dependency

Install dependencies with

```bash
pip install -r requirements.txt
```

If you are using a virtual environment

```bash
python -m venv .venv
source .venvbinactivate    # Linux  macOS
# or
.venvScriptsactivate       # Windows PowerShell
pip install -r requirements.txt
```

---

## Quick Start

To reproduce the main experiments

```bash
python .scriptsrun_full_experiment.py
```

This will generate outputs under

```bash
outputs/results_w_{window_size}_c_{chunk_size}/
```

For example

```bash
outputs/results_w_20_c_5/
```

The generated outputs include

- summary tables
- joint-hit curves
- runtime scaling tables
- trial logs
- comparison summaries

---

## Running Experiments

### Default experiment
Run the main experiment with the current `config.yaml`

```bash
python .scripts/run_full_experiment.py
```

### Changing chunk size  window size
Edit the relevant values in `config.yaml`, then rerun

```bash
python .scripts/run_full_experiment.py
```

### Example settings used in our report

We compare the following four settings

1. `W=20, c=5`
2. `W=20, c=2`
3. `W=20, c=5, stopwords removed`
4. `W=20, c=2, stopwords removed`

---

## Outputs

Each experiment directory contains result artifacts such as

```bash
outputsresults_w_20_c_5
├── tables
│   ├── experimental_setup_summary.csv
│   ├── main_method_comparison.csv
│   ├── stability_persistence.csv
│   ├── gap_to_upper_bound.csv
│   ├── runtime_scaling.csv
│   ├── joint_hit_curve_p_0.5.csv
│   ├── joint_hit_curve_p_0.6.csv
│   └── joint_hit_curve_p_0.7.csv
└── trial_logs
    ├── trials_p_0.5.csv
    ├── trials_p_0.6.csv
    └── trials_p_0.7.csv
```

### Important result files

- `experimental_setup_summary.csv`
  Summary of the actual experiment setup

- `main_method_comparison.csv`  
  Final comparison of single mixed / online / contiguous / oracle

- `stability_persistence.csv`  
  Ever-hit, final-hit, transient failure, and retention

- `gap_to_upper_bound.csv`  
  Gap between online and stronger brute-force baselines

- `runtime_scaling.csv`  
  Runtime growth of brute-force methods as partition size increases

- `joint_hit_curve_p_.csv`  
  Step-by-step joint-hit curves for each mixture ratio

- `trial_logstrials_p_.csv`  
  Per-trial raw logs used for detailed analysis

---

## Key Result Summary

### Final joint Hit@10 of the online method

 Setting  p=0.5  p=0.6  p=0.7 
--------
 `W=20, c=5`  0.4825  0.4650  0.4125 
 `W=20, c=5, no stopwords`  0.64125  0.60875  0.59375 
 `W=20, c=2`  0.83625  0.75250  0.70250 
 `W=20, c=2, no stopwords`  0.92625  0.88250  0.81375 

### Main takeaway from this table

- Reducing chunk size improves online separation much more than expected.
- Stopword removal also helps substantially.
- The best online setting is
  - `W=20`
  - `c=2`
  - `stopwords removed`
- This setting is default setting.
---

## Citation

If you use this repository or build on this project, please cite the project report  proposal associated with this codebase.

Example BibTeX placeholder

```bibtex
@misc{ahn2026mixedintent,
  title={Streaming Mixed-Intent Retrieval with Online Separation and Dual BM25},
  author={SeongJin Ahn},
  year={2026},
  note={Project repository and report}
}
```