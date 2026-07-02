"""The compute-constrained ranking step. Loads precomputed artifacts only —
no raw-data re-parsing, no network, no GPU — so it comfortably fits the
5-minute / 16GB / CPU-only budget even though `precompute.py` upstream may
have taken much longer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ranking_engine import config
from ranking_engine.embeddings import embed_text
from ranking_engine.jd_profile import DEFAULT_JD_PROFILE, JDProfile
from ranking_engine.reasoning import generate_reasoning
from ranking_engine.scorer import composite_score


def load_artifacts() -> tuple[pd.DataFrame, np.ndarray]:
    features_df = pd.read_parquet(config.CANDIDATE_FEATURES_PATH)
    embeddings = np.load(config.CANDIDATE_EMBEDDINGS_PATH)
    if len(features_df) != embeddings.shape[0]:
        raise ValueError(
            f"features ({len(features_df)} rows) and embeddings ({embeddings.shape[0]} rows) "
            "are out of sync — rerun precompute.py"
        )
    return features_df, embeddings


def rank_candidates(
    features_df: pd.DataFrame,
    embeddings: np.ndarray,
    jd: JDProfile = DEFAULT_JD_PROFILE,
    top_n: int = config.TOP_N,
) -> pd.DataFrame:
    jd_embedding = embed_text(jd.query_text)
    semantic_scores = embeddings @ jd_embedding  # both L2-normalized -> cosine similarity
    semantic_scores = (semantic_scores + 1.0) / 2.0  # rescale [-1, 1] -> [0, 1]

    scores = np.empty(len(features_df), dtype=np.float64)
    rows = features_df.to_dict("records")
    for i, row in enumerate(rows):
        scores[i] = composite_score(row, float(semantic_scores[i]))

    features_df = features_df.copy()
    features_df["semantic_score"] = semantic_scores
    # Round before sorting/tie-breaking — the spec's tie-break rule ("equal
    # scores -> candidate_id ascending") is defined on the score as it
    # appears in the CSV, not on unrounded internal floats.
    features_df["final_score"] = scores.round(4)

    ranked = features_df.sort_values(
        by=["final_score", "candidate_id"], ascending=[False, True], kind="mergesort"
    ).head(top_n).reset_index(drop=True)

    reasonings = []
    for _, row in ranked.iterrows():
        matched_skills = [s for s in (row["matched_skills"] or "").split("|") if s]
        career_flags = [f for f in (row["career_flags"] or "").split("|") if f]
        behavioral_details = {
            "recency": row["recency"],
            "response_rate": row["response_rate"],
            "notice_period_days": row["notice_period_days"],
            "last_active_date": row["last_active_date"],
            "open_to_work": row["open_to_work"],
        }
        candidate_stub = {
            "candidate_id": row["candidate_id"],
            "profile": {
                "current_title": row["current_title"],
                "years_of_experience": row["years_of_experience"],
            },
        }
        reasonings.append(
            generate_reasoning(
                candidate_stub, matched_skills, career_flags, row["location_score"],
                behavioral_details, bool(row["is_honeypot"]),
            )
        )

    ranked["rank"] = np.arange(1, len(ranked) + 1)
    ranked["reasoning"] = reasonings
    ranked["score"] = ranked["final_score"]
    return ranked[["candidate_id", "rank", "score", "reasoning"]]
