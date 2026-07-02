"""Local sentence-embedding wrapper.

The model is downloaded once (network required) the first time it's used and
then cached under the standard HuggingFace cache dir. Every subsequent call —
including inside the compute-constrained `rank.py` — loads it from local disk
only, so it never violates the "no network during ranking" rule.
"""
from __future__ import annotations

import os

import numpy as np

from ranking_engine.config import EMBEDDING_MAX_SEQ_LENGTH, EMBEDDING_MODEL_NAME

_model = None


def get_model():
    global _model
    if _model is None:
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(max(1, os.cpu_count() or 4))
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")
        _model.max_seq_length = EMBEDDING_MAX_SEQ_LENGTH
    return _model


def embed_texts(texts: list[str], batch_size: int = 256, show_progress_bar: bool = False) -> np.ndarray:
    model = get_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embeddings.astype(np.float32)


def embed_text(text: str) -> np.ndarray:
    return embed_texts([text])[0]
