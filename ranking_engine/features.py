"""Feature engineering: turns one raw candidate record + a JDProfile into a
handful of interpretable, independently-inspectable scores.

Nothing here calls a network or an LLM — it's plain string matching and
arithmetic over the fields already in the schema, which is what lets it run
on 100K candidates in a couple of seconds.
"""
from __future__ import annotations

from typing import Any

from ranking_engine.jd_profile import JDProfile

_PROFICIENCY_WEIGHT = {"beginner": 0.25, "intermediate": 0.5, "advanced": 0.75, "expert": 1.0}

_AI_SKILL_TERMS = (
    "llm", "rag", "embedding", "fine-tun", "finetun", "lora", "qlora", "peft",
    "prompt", "vector", "pinecone", "weaviate", "qdrant", "milvus", "faiss",
    "elasticsearch", "opensearch", "bge", "e5", "sentence-transformers",
    "sentence transformers",
)

_CODE_TERMS = ("code", "coding", "implement", "built", "wrote", "shipped", "developed", "engineered")


def build_candidate_text(candidate: dict[str, Any]) -> str:
    """Rich free-text representation used for semantic embedding.

    Deliberately includes career-history *descriptions*, not just the skills
    list — this is what lets a candidate whose profile never says "RAG" or
    "vector database" still surface if their actual work (e.g. "built a
    recommendation system serving live traffic") is a semantic match.
    """
    profile = candidate.get("profile", {}) or {}
    career_history = candidate.get("career_history", []) or []
    skills = candidate.get("skills", []) or []

    # Benchmarked deliberately: at 100K candidates, text length is the
    # dominant cost of the (offline, but still finite) embedding pass. This
    # length keeps the free-narrative signal that catches "Tier 5" candidates
    # (summary + current-role description, not just the skills list) while
    # running ~3x faster than embedding full career histories verbatim.
    current_role = next((r for r in career_history if r.get("is_current")), None)
    if current_role is None and career_history:
        current_role = sorted(career_history, key=lambda r: r.get("start_date") or "", reverse=True)[0]
    current_role = current_role or {}

    parts = [
        profile.get("headline", ""),
        profile.get("summary", "")[:220],
        f"{current_role.get('title', '')}: {(current_role.get('description') or '')[:200]}",
    ]
    top_skills = sorted(skills, key=lambda s: s.get("endorsements", 0) or 0, reverse=True)[:10]
    if top_skills:
        parts.append("Skills: " + ", ".join(s.get("name", "") for s in top_skills))
    text = " \n".join(p for p in parts if p)
    return text[:600]


def _has_any(text: str, terms: tuple[str, ...]) -> bool:
    return any(t in text for t in terms)


def skill_match_score(skills: list[dict[str, Any]], jd: JDProfile) -> tuple[float, float, list[str]]:
    """Returns (required_score, nice_to_have_score, matched_skill_names)."""

    def _score_groups(groups: tuple[tuple[str, ...], ...]) -> tuple[float, list[str]]:
        matched_names: list[str] = []
        group_scores = []
        for group in groups:
            best_val = 0.0
            best_name = None
            for skill in skills:
                name = (skill.get("name") or "").lower()
                if not name or not any(term in name for term in group):
                    continue
                prof = _PROFICIENCY_WEIGHT.get(skill.get("proficiency"), 0.5)
                duration = float(skill.get("duration_months") or 0)
                endorsements = float(skill.get("endorsements") or 0)
                duration_trust = min(1.0, duration / 12.0)
                if prof >= 1.0 and duration < 3:
                    # "expert" claimed after <3 months of use — heavily discount,
                    # this is exactly the keyword-stuffer signature.
                    duration_trust *= 0.25
                endorsement_trust = min(1.0, 0.5 + endorsements / 20.0)
                val = prof * (0.5 + 0.5 * duration_trust) * (0.7 + 0.3 * endorsement_trust)
                if val > best_val:
                    best_val, best_name = val, skill.get("name")
            group_scores.append(best_val)
            if best_name:
                matched_names.append(best_name)
        if not groups:
            return 0.0, matched_names
        coverage = sum(1 for v in group_scores if v > 0) / len(groups)
        weighted = sum(group_scores) / len(groups)
        return 0.5 * coverage + 0.5 * weighted, matched_names

    required_score, required_matches = _score_groups(jd.required_skill_groups)
    nice_score, nice_matches = _score_groups(jd.nice_to_have_skill_groups)
    # A skill can legitimately satisfy two groups (e.g. "Elasticsearch" reads
    # as both a vector-db hit and a retrieval/ranking hit) — dedupe for display.
    deduped = list(dict.fromkeys(required_matches + nice_matches))
    return required_score, nice_score, deduped[:6]


def _experience_fit(years: float, jd: JDProfile) -> float:
    if jd.experience_ideal_low <= years <= jd.experience_ideal_high:
        return 1.0
    if years < jd.experience_ideal_low:
        if years <= jd.experience_min:
            return max(0.15, 0.35 * (years / max(jd.experience_min, 0.5)))
        span = jd.experience_ideal_low - jd.experience_min
        frac = (years - jd.experience_min) / span if span > 0 else 1.0
        return 0.35 + 0.65 * frac
    span = jd.experience_max - jd.experience_ideal_high
    over_frac = (years - jd.experience_ideal_high) / span if span > 0 else 1.0
    return max(0.35, 1.0 - 0.5 * min(1.0, over_frac))


def _recent_ai_only_trap(skills: list[dict[str, Any]], career_history: list[dict[str, Any]],
                          years_of_experience: float) -> bool:
    ai_skills = [s for s in skills if any(t in (s.get("name") or "").lower() for t in _AI_SKILL_TERMS)]
    if not ai_skills or years_of_experience < 3:
        return False
    all_recent = all((s.get("duration_months") or 0) <= 12 for s in ai_skills)
    if not all_recent:
        return False
    older_roles_are_ai = any(
        _has_any(((r.get("title") or "") + " " + (r.get("description") or "")).lower(), _AI_SKILL_TERMS)
        for r in career_history if not r.get("is_current")
    )
    return not older_roles_are_ai


def career_fit_score(candidate: dict[str, Any], jd: JDProfile) -> tuple[float, list[str]]:
    profile = candidate.get("profile", {}) or {}
    career_history = candidate.get("career_history", []) or []
    skills = candidate.get("skills", []) or []
    years = float(profile.get("years_of_experience") or 0)

    combined_text = " ".join(
        [profile.get("headline", ""), profile.get("summary", "")]
        + [f"{r.get('title', '')} {r.get('description', '')}" for r in career_history]
    ).lower()

    score = _experience_fit(years, jd)
    flags: list[str] = []

    if _has_any(combined_text, jd.disqualifier_terms_research_only) and not _has_any(
        combined_text, jd.disqualifier_terms_production
    ):
        score *= 0.35
        flags.append("pure_research_background_no_production")

    if _recent_ai_only_trap(skills, career_history, years):
        score *= 0.55
        flags.append("ai_experience_only_recent_no_prior_ml")

    current_role = next((r for r in career_history if r.get("is_current")), None)
    if current_role:
        title_l = (current_role.get("title") or "").lower()
        tenure = current_role.get("duration_months") or 0
        desc_l = (current_role.get("description") or "").lower()
        if _has_any(title_l, jd.disqualifier_terms_management) and tenure >= 18 and not _has_any(desc_l, _CODE_TERMS):
            score *= 0.6
            flags.append("management_role_no_recent_hands_on_code")

    if career_history:
        all_services = all(
            _has_any(((r.get("company") or "") + " " + (r.get("industry") or "")).lower(), jd.services_company_terms)
            for r in career_history
        )
        if all_services:
            score *= 0.85
            flags.append("services_only_no_product_company")

    total_months = sum(r.get("duration_months", 0) or 0 for r in career_history)
    if len(career_history) >= 3 and total_months / len(career_history) < 8:
        score *= 0.85
        flags.append("short_average_tenure")

    return max(0.0, min(1.0, score)), flags


def location_fit_score(candidate: dict[str, Any], jd: JDProfile) -> float:
    profile = candidate.get("profile", {}) or {}
    location = (profile.get("location") or "").lower()
    country = (profile.get("country") or "").lower()
    signals = candidate.get("redrob_signals", {}) or {}
    willing_to_relocate = bool(signals.get("willing_to_relocate"))

    if any(city in location for city in jd.preferred_locations):
        return 1.0
    if any(city in location for city in jd.acceptable_locations) or "india" in country:
        return 0.85 if willing_to_relocate else 0.75
    return 0.45 if willing_to_relocate else 0.2


def behavioral_modifier(candidate: dict[str, Any], modifier_min: float, modifier_max: float) -> tuple[float, dict[str, Any]]:
    """Multiplicative modifier from the 23 Redrob activity/engagement signals."""
    from datetime import datetime

    from ranking_engine.config import REFERENCE_DATE

    signals = candidate.get("redrob_signals", {}) or {}
    ref = datetime.strptime(REFERENCE_DATE, "%Y-%m-%d").date()

    sub_scores = []

    last_active = signals.get("last_active_date")
    if last_active:
        try:
            last_active_date = datetime.strptime(last_active[:10], "%Y-%m-%d").date()
            days_since = (ref - last_active_date).days
            recency = max(0.0, 1.0 - days_since / 180.0)
        except ValueError:
            recency = 0.5
    else:
        recency = 0.3
    sub_scores.append(recency)

    sub_scores.append(1.0 if signals.get("open_to_work_flag") else 0.55)
    sub_scores.append(float(signals.get("recruiter_response_rate") or 0))

    notice = signals.get("notice_period_days")
    if notice is not None:
        sub_scores.append(max(0.2, 1.0 - notice / 120.0))

    interview_rate = signals.get("interview_completion_rate")
    if interview_rate is not None:
        sub_scores.append(float(interview_rate))

    offer_rate = signals.get("offer_acceptance_rate")
    if offer_rate is not None and offer_rate >= 0:
        sub_scores.append(float(offer_rate))

    github = signals.get("github_activity_score")
    if github is not None and github >= 0:
        sub_scores.append(min(1.0, github / 80.0))

    completeness = signals.get("profile_completeness_score")
    if completeness is not None:
        sub_scores.append(float(completeness) / 100.0)

    demand_signal = 0.0
    demand_count = 0
    for key, cap in (("search_appearance_30d", 20), ("saved_by_recruiters_30d", 10), ("profile_views_received_30d", 30)):
        val = signals.get(key)
        if val is not None:
            demand_signal += min(1.0, val / cap)
            demand_count += 1
    if demand_count:
        sub_scores.append(demand_signal / demand_count)

    for flag_key in ("verified_email", "verified_phone", "linkedin_connected"):
        sub_scores.append(1.0 if signals.get(flag_key) else 0.7)

    avg = sum(sub_scores) / len(sub_scores) if sub_scores else 0.7
    modifier = modifier_min + (modifier_max - modifier_min) * avg

    details = {
        "recency": round(recency, 3),
        "response_rate": signals.get("recruiter_response_rate"),
        "notice_period_days": signals.get("notice_period_days"),
        "last_active_date": last_active,
        "open_to_work": signals.get("open_to_work_flag"),
    }
    return modifier, details
