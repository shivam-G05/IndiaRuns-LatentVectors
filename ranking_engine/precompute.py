"""Offline pre-computation: the one step allowed to take longer than the
5-minute ranking budget (per submission_spec.md section 10.3 — "pre-
computation may exceed the 5-minute window, but the ranking step that
produces the CSV must complete within it").

Walks candidates.jsonl once, computes every non-embedding feature per
candidate, embeds each candidate's free-text profile with a local
sentence-transformers model, and writes two artifacts:

  data/processed/candidate_features.parquet  (row i  <-> candidate i)
  data/processed/candidate_embeddings.npy    (row i  <-> candidate i)

rank.py only ever reads these two files plus the JD text — it never
re-parses the raw 100K-row candidates.jsonl.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ranking_engine import config
from ranking_engine.data_loader import iter_candidates
from ranking_engine.embeddings import embed_texts
from ranking_engine.jd_profile import DEFAULT_JD_PROFILE
from ranking_engine.scorer import compute_candidate_row


def run_precompute(
    candidates_path: str | None = None,
    batch_size: int = 256,
    features_out: str | None = None,
    embeddings_out: str | None = None,
) -> None:
    candidates_path = candidates_path or str(config.DEFAULT_CANDIDATES_PATH)
    features_out = Path(features_out or config.CANDIDATE_FEATURES_PATH)
    embeddings_out = Path(embeddings_out or config.CANDIDATE_EMBEDDINGS_PATH)
    features_out.parent.mkdir(parents=True, exist_ok=True)
    embeddings_out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    rows: list[dict] = []
    texts: list[str] = []

    print(f"[precompute] reading {candidates_path} ...")
    for i, candidate in enumerate(iter_candidates(candidates_path)):
        row = compute_candidate_row(candidate, DEFAULT_JD_PROFILE)
        texts.append(row.pop("candidate_text"))
        rows.append(row)
        if (i + 1) % 10000 == 0:
            print(f"[precompute] processed {i + 1} candidates ({time.time() - t0:.1f}s)")

    print(f"[precompute] feature pass done for {len(rows)} candidates in {time.time() - t0:.1f}s")

    t1 = time.time()
    print("[precompute] embedding candidate profiles (local model, CPU) ...")
    embeddings = embed_texts(texts, batch_size=batch_size, show_progress_bar=True)
    print(f"[precompute] embeddings done in {time.time() - t1:.1f}s, shape={embeddings.shape}")

    df = pd.DataFrame(rows)
    df.to_parquet(features_out, index=False)
    np.save(embeddings_out, embeddings)

    print(f"[precompute] wrote {features_out}")
    print(f"[precompute] wrote {embeddings_out}")
    print(f"[precompute] total time {time.time() - t0:.1f}s")
    print(f"[precompute] honeypots flagged: {int(df['is_honeypot'].sum())} / {len(df)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute candidate features + embeddings.")
    parser.add_argument("--candidates", default=None, help="Path to candidates.jsonl")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--features-out", default=None)
    parser.add_argument("--embeddings-out", default=None)
    args = parser.parse_args()
    run_precompute(args.candidates, args.batch_size, args.features_out, args.embeddings_out)


if __name__ == "__main__":
    main()
