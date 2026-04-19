# src/mir/config.py

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import json

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:
    import tomli as tomllib  # type: ignore

import yaml


@dataclass
class DataConfig:
    corpus_path: str
    format: str = "csv"  # csv | json
    text_field: str = "text"
    id_field: Optional[str] = None
    lowercase: bool = True
    remove_stopwords: bool = True
    min_bigram_freq: int = 5


@dataclass
class RetrievalConfig:
    backend: str = "bm25_inmemory"  # bm25_inmemory | bm25_indexed
    top_k: int = 10
    k1: float = 1.5
    b: float = 0.75


@dataclass
class StreamingConfig:
    window_size: int = 20
    stride: int = 5
    pi_init: float = 0.5
    update_rate: float = 0.1
    use_sliding_window: bool = True
    chunk_size: int = 2


@dataclass
class EvaluationConfig:
    metrics: list[str] = field(
        default_factory=lambda: ["hit@k", "mrr@k", "time_to_identification"]
    )
    k: int = 10
    num_trials: int = 10
    seed: int = 42


@dataclass
class CalibrationConfig:
    enabled: bool = True
    sample_size: int = 100
    max_window_size: int = 20
    pass_threshold: float = 0.9
    aggregation_quantile: float = 0.9
    output_dir: str = "outputs/calibration"


@dataclass
class ExperimentConfig:
    data: DataConfig
    retrieval: RetrievalConfig
    streaming: StreamingConfig
    evaluation: EvaluationConfig
    calibration: CalibrationConfig
    output_dir: str = "outputs/runs"

    @staticmethod
    def from_dict(config_dict: Dict[str, Any]) -> "ExperimentConfig":
        return ExperimentConfig(
            data=DataConfig(**config_dict["data"]),
            retrieval=RetrievalConfig(**config_dict["retrieval"]),
            streaming=StreamingConfig(**config_dict["streaming"]),
            evaluation=EvaluationConfig(**config_dict["evaluation"]),
            calibration=CalibrationConfig(**config_dict.get("calibration", {})),
            output_dir=config_dict.get("output_dir", "outputs/runs"),
        )


def load_config(path: str | Path) -> ExperimentConfig:
    """
    Load configuration from YAML, TOML, or JSON.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    if path.suffix in {".yaml", ".yml"}:
        with open(path, "r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f)

    elif path.suffix == ".toml":
        with open(path, "rb") as f:
            config_dict = tomllib.load(f)

    elif path.suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            config_dict = json.load(f)

    else:
        raise ValueError("Unsupported config format. Use YAML, TOML, or JSON.")

    return ExperimentConfig.from_dict(config_dict)