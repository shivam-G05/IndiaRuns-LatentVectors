#!/usr/bin/env python
"""Pulls the full candidate record (career history, education, redrob
signals) for every candidate_id in a submission CSV, so the dashboard can
show rich detail without the Node backend ever touching the 100K-row
candidates.jsonl directly.

    python scripts/export_shortlist_details.py \
        --submission output/submission.csv \
        --candidates data/raw/candidates.jsonl \
        --out output/shortlist_details.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ranking_engine.data_loader import iter_candidates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", required=True)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(args.submission, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        wanted_ids = {row["candidate_id"] for row in reader}

    details = {}
    for candidate in iter_candidates(args.candidates):
        cid = candidate["candidate_id"]
        if cid in wanted_ids:
            details[cid] = candidate
            if len(details) == len(wanted_ids):
                break

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(details, f, ensure_ascii=False)

    print(f"Wrote {len(details)} candidate details to {args.out}")


if __name__ == "__main__":
    main()
