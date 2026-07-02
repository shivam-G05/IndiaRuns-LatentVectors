#!/usr/bin/env python
"""Prints the curated JD profile as JSON, for the dashboard's JD panel."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ranking_engine.jd_profile import DEFAULT_JD_PROFILE


def main() -> None:
    jd = DEFAULT_JD_PROFILE
    print(json.dumps({
        "query_text": jd.query_text,
        "title_keywords": list(jd.title_keywords),
        "experience_ideal_low": jd.experience_ideal_low,
        "experience_ideal_high": jd.experience_ideal_high,
        "preferred_locations": list(jd.preferred_locations),
        "required_skill_groups": [list(g) for g in jd.required_skill_groups],
        "nice_to_have_skill_groups": [list(g) for g in jd.nice_to_have_skill_groups],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
