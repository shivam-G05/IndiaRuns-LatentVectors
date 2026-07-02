#!/usr/bin/env python
"""Re-rank against a custom, user-pasted JD and print JSON to stdout.

Used only by the interactive dashboard (backend/src/controllers/controller.js
-> POST /api/rank). Reuses the same precomputed candidate artifacts and the
same scoring code as rank.py — the only difference is the JD text comes from
stdin instead of the bundled default, and results are dumped as JSON rather
than CSV. Not part of the scored submission pipeline.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ranking_engine.jd_profile import DEFAULT_JD_PROFILE, build_dynamic_jd_profile
from ranking_engine.pipeline import load_artifacts, rank_candidates


def main() -> None:
    jd_text = sys.stdin.read().strip()
    jd = build_dynamic_jd_profile(jd_text) if jd_text else DEFAULT_JD_PROFILE

    features_df, embeddings = load_artifacts()
    ranked = rank_candidates(features_df, embeddings, jd=jd, top_n=100)

    out = ranked.to_dict("records")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
