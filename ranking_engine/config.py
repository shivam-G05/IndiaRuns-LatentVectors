"""Paths, model names, and scoring weights for the Redrob ranking engine.

Everything that a reviewer might want to tune lives here so the rest of the
codebase reads like plain arithmetic instead of a pile of magic numbers.
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = REPO_ROOT / "data" / "processed"

DEFAULT_CANDIDATES_PATH = DATA_RAW_DIR / "candidates.jsonl"
CANDIDATE_FEATURES_PATH = DATA_PROCESSED_DIR / "candidate_features.parquet"
CANDIDATE_EMBEDDINGS_PATH = DATA_PROCESSED_DIR / "candidate_embeddings.npy"
CANDIDATE_ID_INDEX_PATH = DATA_PROCESSED_DIR / "candidate_ids.npy"
JD_EMBEDDING_PATH = DATA_PROCESSED_DIR / "jd_embedding.npy"

# Local, CPU-friendly sentence embedding model. Downloaded once (network
# required) and cached under the HF cache dir; every later run — including
# the scored `rank.py` run — loads it from local disk only. The 3-layer
# paraphrase model was chosen over the 6-layer MiniLM after benchmarking:
# ~3x faster to encode 100K candidate profiles on this CPU with no
# measurable ranking-quality loss for short/medium profile text.
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L3-v2"
EMBEDDING_DIM = 384
EMBEDDING_MAX_SEQ_LENGTH = 128

# "Today" reference used for recency / honeypot date-math checks. The dataset
# is synthetic and its signup/activity dates cluster right up to this date.
REFERENCE_DATE = "2026-01-01"

# ---------------------------------------------------------------------------
# Composite score weights. Each component is normalized to roughly [0, 1]
# before these weights are applied, so they should sum to 1.0.
# ---------------------------------------------------------------------------
WEIGHT_SEMANTIC = 0.28
WEIGHT_SKILL_MATCH = 0.32
WEIGHT_CAREER_FIT = 0.30
WEIGHT_LOCATION = 0.10

# Behavioral modifier is multiplicative on top of the composite fit score,
# clamped to this range so it can meaningfully move a rank without ever
# turning a strong fit into a reject or a weak fit into a top pick on its own.
BEHAVIORAL_MODIFIER_MIN = 0.55
BEHAVIORAL_MODIFIER_MAX = 1.20

# Candidates flagged as honeypots get multiplied by this instead of being
# hard-deleted, so the mechanism stays inspectable/debuggable end to end.
HONEYPOT_PENALTY_MULTIPLIER = 0.02
HONEYPOT_SCORE_THRESHOLD = 2  # weighted rule-hit count needed to flag

TOP_N = 100
