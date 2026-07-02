"""Per-candidate feature computation (everything except the embedding, which
is batched separately in precompute.py for speed) and the final composite
scoring formula used both at precompute time and at rank time.
"""
from __future__ import annotations

from typing import Any

from ranking_engine import config
from ranking_engine.features import (
    behavioral_modifier,
    build_candidate_text,
    career_fit_score,
    location_fit_score,
    skill_match_score,
)
from ranking_engine.honeypot import honeypot_score, is_honeypot as _is_honeypot
from ranking_engine.jd_profile import JDProfile


def compute_candidate_row(candidate: dict[str, Any], jd: JDProfile) -> dict[str, Any]:
    """All non-embedding features for one candidate, as a flat dict ready for
    a DataFrame row. Called once per candidate during precompute.
    """
    profile = candidate.get("profile", {}) or {}
    skills = candidate.get("skills", []) or []

    required_skill_score, nice_skill_score, matched_skills = skill_match_score(skills, jd)
    career_score, career_flags = career_fit_score(candidate, jd)
    location_score = location_fit_score(candidate, jd)
    modifier, behavioral_details = behavioral_modifier(
        candidate, config.BEHAVIORAL_MODIFIER_MIN, config.BEHAVIORAL_MODIFIER_MAX
    )
    hp_score = honeypot_score(candidate)

    return {
        "candidate_id": candidate["candidate_id"],
        "current_title": profile.get("current_title", ""),
        "years_of_experience": float(profile.get("years_of_experience") or 0),
        "required_skill_score": required_skill_score,
        "nice_skill_score": nice_skill_score,
        "matched_skills": "|".join(matched_skills),
        "career_score": career_score,
        "career_flags": "|".join(career_flags),
        "location_score": location_score,
        "behavioral_modifier": modifier,
        "recency": behavioral_details.get("recency"),
        "response_rate": behavioral_details.get("response_rate"),
        "notice_period_days": behavioral_details.get("notice_period_days"),
        "last_active_date": behavioral_details.get("last_active_date"),
        "open_to_work": bool(behavioral_details.get("open_to_work")),
        "honeypot_score": hp_score,
        "is_honeypot": hp_score >= config.HONEYPOT_SCORE_THRESHOLD,
        "candidate_text": build_candidate_text(candidate),
    }


def composite_score(row: dict[str, Any] | Any, semantic_score: float) -> float:
    """The final ranking formula: a weighted blend of (semantic, skill,
    career, location) fit scores, scaled by a behavioral modifier, then
    crushed if the profile is flagged as a honeypot.
    """
    skill_score = min(1.0, 0.85 * row["required_skill_score"] + 0.15 * row["nice_skill_score"])
    base = (
        config.WEIGHT_SEMANTIC * semantic_score
        + config.WEIGHT_SKILL_MATCH * skill_score
        + config.WEIGHT_CAREER_FIT * row["career_score"]
        + config.WEIGHT_LOCATION * row["location_score"]
    )
    score = base * row["behavioral_modifier"]
    if row["is_honeypot"]:
        score *= config.HONEYPOT_PENALTY_MULTIPLIER
    # Divide by the true ceiling (base<=1.0 * max modifier) instead of
    # clipping — clipping would flatten the best candidates into ties at
    # 1.0 and destroy exactly the differentiation among top picks that
    # NDCG@10 rewards.
    score /= config.BEHAVIORAL_MODIFIER_MAX
    return max(0.0, min(1.0, score))
