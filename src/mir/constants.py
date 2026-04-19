# src/mir/constants.py

# -------------------------
# Global Randomness
# -------------------------

DEFAULT_RANDOM_SEED: int = 42


# -------------------------
# Intent Labels
# -------------------------

LABEL_A: str = "A"
LABEL_B: str = "B"

INTENT_LABELS = [LABEL_A, LABEL_B]


# -------------------------
# Numerical Stability
# -------------------------

EPS: float = 1e-8


# -------------------------
# Retrieval Defaults
# -------------------------

DEFAULT_TOP_K: int = 10
DEFAULT_K1: float = 1.5
DEFAULT_B: float = 0.75


# -------------------------
# Supported Metrics
# -------------------------

SUPPORTED_METRICS = {
    "hit@k",
    "mrr@k",
    "time_to_identification",
}