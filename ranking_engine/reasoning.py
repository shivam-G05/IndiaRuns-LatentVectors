"""Template-based, fact-grounded reasoning generation.

No LLM call here on purpose — Section 3 of the submission spec forbids
network access during the ranking step, and a hallucinated "the candidate
has strong Kubernetes experience" that isn't actually in their profile is
exactly what Stage 4 manual review penalizes. Every fact inserted below is
read directly off the candidate record, so it can't say anything that isn't
true of the profile. Variety across candidates comes from which facts are
actually salient for that person, not from LLM paraphrasing.
"""
from __future__ import annotations

import zlib
from typing import Any


def _variant(candidate_id: str, n: int) -> int:
    return zlib.crc32(candidate_id.encode("utf-8")) % n


def _pick_concern(candidate: dict[str, Any], career_flags: list[str], location_score: float,
                   behavioral_details: dict[str, Any]) -> str | None:
    signals = candidate.get("redrob_signals", {}) or {}

    if "pure_research_background_no_production" in career_flags:
        return "background reads as research-only with no clear production deployment"
    if "ai_experience_only_recent_no_prior_ml" in career_flags:
        return "AI-specific skills are all under a year of use with no earlier ML background behind them"
    if "management_role_no_recent_hands_on_code" in career_flags:
        return "current role looks management-heavy with no recent hands-on coding in the description"
    notice = behavioral_details.get("notice_period_days")
    if notice is not None and notice >= 75:
        return f"notice period is long at {notice} days"
    response_rate = behavioral_details.get("response_rate")
    if response_rate is not None and response_rate < 0.35:
        return f"recruiter response rate is on the low side ({response_rate:.2f})"
    if location_score < 0.5:
        return "based outside the preferred Pune/Noida/Tier-1 India locations"
    if "services_only_no_product_company" in career_flags:
        return "career so far has been IT-services companies rather than product companies"
    if "short_average_tenure" in career_flags:
        return "job tenure has run short across recent roles"
    if not behavioral_details.get("open_to_work"):
        return "not currently flagged as open to work"
    return None


def _pick_strength(behavioral_details: dict[str, Any]) -> str | None:
    recency = behavioral_details.get("recency", 0)
    response_rate = behavioral_details.get("response_rate")
    notice = behavioral_details.get("notice_period_days")
    if response_rate is not None and response_rate >= 0.7:
        return f"strong recruiter response rate ({response_rate:.2f})"
    if recency >= 0.85:
        return "recently active on the platform"
    if notice is not None and notice <= 20:
        return f"short {notice}-day notice period"
    return None


def generate_reasoning(
    candidate: dict[str, Any],
    matched_skills: list[str],
    career_flags: list[str],
    location_score: float,
    behavioral_details: dict[str, Any],
    is_honeypot: bool,
) -> str:
    profile = candidate.get("profile", {}) or {}
    candidate_id = candidate["candidate_id"]
    title = profile.get("current_title", "Candidate")
    years = profile.get("years_of_experience", 0)

    if is_honeypot:
        return (
            f"{title} profile with {years:.1f} yrs shows internally inconsistent career/skill data "
            "(duration math or timeline doesn't add up) — excluded as a likely honeypot."
        )

    skills_part = ""
    if matched_skills:
        shown = matched_skills[:3]
        skills_part = ", ".join(shown)

    strength = _pick_strength(behavioral_details)
    concern = _pick_concern(candidate, career_flags, location_score, behavioral_details)

    variant = _variant(candidate_id, 3)

    if variant == 0:
        sentence = f"{title} with {years:.1f} yrs experience"
        if skills_part:
            sentence += f"; matches JD on {skills_part}"
        if strength:
            sentence += f"; {strength}"
        if concern:
            sentence += f", though {concern}"
        sentence += "."
    elif variant == 1:
        sentence = f"{years:.1f} years as {title}"
        if skills_part:
            sentence += f", with hands-on {skills_part}"
        sentence += " relevant to the ranking/retrieval mandate in the JD."
        if concern:
            sentence += f" Main concern: {concern}."
        elif strength:
            sentence += f" Also {strength}."
    else:
        parts = [f"{title}, {years:.1f} yrs."]
        if skills_part:
            parts.append(f"Direct overlap on {skills_part}.")
        if concern:
            parts.append(f"Watch-out: {concern}.")
        elif strength:
            parts.append(f"Plus: {strength}.")
        sentence = " ".join(parts)

    return sentence.strip()
