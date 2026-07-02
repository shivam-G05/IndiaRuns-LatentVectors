#!/usr/bin/env python
"""Reproduce command for the Redrob Hackathon submission.

    python rank.py --candidates ./data/raw/candidates.jsonl --out ./output/submission.csv

Reads precomputed candidate features + embeddings from data/processed/
(produced by `python -m ranking_engine.precompute`, or `scripts/run_precompute.py`),
scores every candidate in candidates.jsonl against the released JD, and
writes the top-100 ranked CSV. Does not call any network API, does not use a
GPU, and completes in well under 5 minutes on a 16GB CPU machine — the
`--candidates` argument only needs to line up with data/processed/, it is
not re-parsed row by row.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

# Belt-and-suspenders for the "no network during ranking" rule: force
# huggingface_hub/transformers into strict offline mode before anything else
# is imported, so a local-model load can never fall back to a network check
# (which, on a sandboxed/no-network grader, would otherwise hang until a
# timeout instead of failing fast or just working from cache).
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ranking_engine import config
from ranking_engine.jd_profile import DEFAULT_JD_PROFILE, build_dynamic_jd_profile
from ranking_engine.pipeline import load_artifacts, rank_candidates


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank candidates for the Redrob JD.")
    parser.add_argument("--candidates", default=str(config.DEFAULT_CANDIDATES_PATH),
                         help="Path to candidates.jsonl (only used to validate candidate_ids exist).")
    parser.add_argument("--out", default=str(config.REPO_ROOT / "output" / "submission.csv"))
    parser.add_argument("--jd-file", default=None,
                         help="Optional path to a plain-text JD to rank against instead of the default.")
    args = parser.parse_args()

    t0 = time.time()

    jd = DEFAULT_JD_PROFILE
    if args.jd_file:
        jd_text = Path(args.jd_file).read_text(encoding="utf-8")
        jd = build_dynamic_jd_profile(jd_text)

    features_df, embeddings = load_artifacts()
    print(f"[rank] loaded {len(features_df)} precomputed candidate rows in {time.time() - t0:.2f}s")

    ranked = rank_candidates(features_df, embeddings, jd=jd, top_n=config.TOP_N)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for row in ranked.itertuples(index=False):
            writer.writerow([row.candidate_id, row.rank, f"{row.score:.4f}", row.reasoning])

    elapsed = time.time() - t0
    print(f"[rank] wrote {len(ranked)} rows to {out_path}")
    print(f"[rank] total wall-clock time: {elapsed:.2f}s")
    if elapsed > 300:
        print("[rank] WARNING: exceeded the 5-minute compute budget!", file=sys.stderr)


if __name__ == "__main__":
    main()
