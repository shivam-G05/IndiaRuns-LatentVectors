#!/usr/bin/env python
"""Prints quick dataset/pipeline stats as JSON, for the dashboard's header."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from ranking_engine import config


def main() -> None:
    stats = {"features_ready": config.CANDIDATE_FEATURES_PATH.exists()}
    if stats["features_ready"]:
        df = pd.read_parquet(config.CANDIDATE_FEATURES_PATH)
        stats["total_candidates"] = int(len(df))
        stats["honeypots_flagged"] = int(df["is_honeypot"].sum())
        stats["honeypot_rate_pct"] = round(100 * df["is_honeypot"].mean(), 3)
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
