"""Rule-based honeypot detection.

The hackathon plants ~80 candidates out of 100K with "subtly impossible"
profiles (e.g. years of tenure that don't add up, "expert" skills used for
zero months) and disqualifies any submission with a >10% honeypot rate in
its top 100. There's no ground-truth label for this in the released data —
these rules are our own read of what "impossible" means given the schema,
built from internal consistency checks rather than any external fact
(company founding dates aren't in the schema, so we can't check those).

Each rule below returns True/False for a single candidate record. A
candidate is flagged once its weighted rule-hit count reaches
`HONEYPOT_SCORE_THRESHOLD` (see config.py) — two independent inconsistencies,
or one severe one counted twice.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any

from ranking_engine.config import HONEYPOT_SCORE_THRESHOLD, REFERENCE_DATE

_REF_DATE = datetime.strptime(REFERENCE_DATE, "%Y-%m-%d").date()


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return datetime.strptime(value[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def _months_between(start: date, end: date) -> float:
    return (end.year - start.year) * 12 + (end.month - start.month) + (end.day - start.day) / 30.0


def _rule_duration_math_error(career_history: list[dict[str, Any]]) -> int:
    """A single role's stated duration_months disagrees with its own dates."""
    hits = 0
    for role in career_history:
        start = _parse_date(role.get("start_date"))
        if start is None:
            continue
        end = _parse_date(role.get("end_date")) or _REF_DATE
        expected = _months_between(start, end)
        stated = role.get("duration_months")
        if stated is None:
            continue
        if abs(expected - stated) > 6:
            hits += 1
    return hits


def _rule_total_experience_overflow(profile: dict[str, Any], career_history: list[dict[str, Any]]) -> bool:
    """Sum of job durations can't legitimately exceed stated total experience."""
    total_months = sum(r.get("duration_months", 0) or 0 for r in career_history)
    yoe_months = float(profile.get("years_of_experience", 0) or 0) * 12
    return total_months > yoe_months * 1.25 + 9


def _rule_concurrent_current_roles(career_history: list[dict[str, Any]]) -> bool:
    return sum(1 for r in career_history if r.get("is_current")) > 1


def _rule_overlapping_roles(career_history: list[dict[str, Any]]) -> bool:
    spans = []
    for r in career_history:
        start = _parse_date(r.get("start_date"))
        if start is None:
            continue
        end = _parse_date(r.get("end_date")) or _REF_DATE
        spans.append((start, end))
    spans.sort()
    for i in range(len(spans) - 1):
        _, end_i = spans[i]
        start_next, _ = spans[i + 1]
        if (end_i - start_next).days > 31:
            return True
    return False


def _rule_instant_expertise(skills: list[dict[str, Any]]) -> bool:
    """3+ skills claimed as 'expert' with (near) zero months of actual use."""
    count = sum(
        1 for s in skills
        if s.get("proficiency") == "expert" and (s.get("duration_months") or 0) <= 2
    )
    return count >= 3


def _rule_career_before_education(profile: dict[str, Any], career_history: list[dict[str, Any]],
                                   education: list[dict[str, Any]]) -> bool:
    if not education or not career_history:
        return False
    latest_end_year = max((e.get("end_year") or 0) for e in education)
    starts = [_parse_date(r.get("start_date")) for r in career_history]
    starts = [s for s in starts if s is not None]
    if not starts or latest_end_year <= 0:
        return False
    earliest_start = min(starts)
    return earliest_start.year < latest_end_year - 1


def honeypot_score(candidate: dict[str, Any]) -> int:
    """Weighted count of independent internal-consistency violations."""
    profile = candidate.get("profile", {}) or {}
    career_history = candidate.get("career_history", []) or []
    skills = candidate.get("skills", []) or []
    education = candidate.get("education", []) or []

    score = 0
    score += 2 if _rule_duration_math_error(career_history) >= 1 else 0
    score += 2 if _rule_total_experience_overflow(profile, career_history) else 0
    score += 2 if _rule_concurrent_current_roles(career_history) else 0
    score += 1 if _rule_overlapping_roles(career_history) else 0
    score += 2 if _rule_instant_expertise(skills) else 0
    score += 1 if _rule_career_before_education(profile, career_history, education) else 0
    return score


def is_honeypot(candidate: dict[str, Any]) -> bool:
    return honeypot_score(candidate) >= HONEYPOT_SCORE_THRESHOLD
