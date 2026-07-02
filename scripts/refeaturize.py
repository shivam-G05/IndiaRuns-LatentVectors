#!/usr/bin/env python
"""Recompute only the non-embedding feature columns and overwrite
candidate_features.parquet, without touching candidate_embeddings.npy.

Useful after a features.py tweak that doesn't change build_candidate_text
(so the embeddings are still valid) — avoids re-running the expensive
embedding pass. Row order is guaranteed to match embeddings.npy as long as
candidates.jsonl hasn't changed, since both passes iterate it in file order.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from ranking_engine import config
from ranking_engine.data_loader import iter_candidates
from ranking_engine.jd_profile import DEFAULT_JD_PROFILE
from ranking_engine.scorer import compute_candidate_row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", default=str(config.DEFAULT_CANDIDATES_PATH))
    parser.add_argument("--features-out", default=str(config.CANDIDATE_FEATURES_PATH))
    args = parser.parse_args()

    t0 = time.time()
    rows = []
    for i, candidate in enumerate(iter_candidates(args.candidates)):
        row = compute_candidate_row(candidate, DEFAULT_JD_PROFILE)
        row.pop("candidate_text", None)
        rows.append(row)
        if (i + 1) % 20000 == 0:
            print(f"[refeaturize] processed {i + 1} ({time.time() - t0:.1f}s)")

    df = pd.DataFrame(rows)
    Path(args.features_out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.features_out, index=False)
    print(f"[refeaturize] wrote {len(df)} rows to {args.features_out} in {time.time() - t0:.1f}s")
    print(f"[refeaturize] honeypots flagged: {int(df['is_honeypot'].sum())}")


if __name__ == "__main__":
    main()
