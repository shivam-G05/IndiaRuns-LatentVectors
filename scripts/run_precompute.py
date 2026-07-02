#!/usr/bin/env python
"""Convenience wrapper: `python scripts/run_precompute.py [--candidates PATH]`

This is the pre-computation step referenced in submission_metadata.yaml
(pre_computation_required: true). It is allowed to take longer than the
5-minute ranking budget — see submission_spec.md section 10.3. On a 12-core
CPU laptop it takes roughly 60-70 minutes for the full 100K candidates.jsonl.
Re-run it whenever candidates.jsonl or the JD profile (ranking_engine/jd_profile.py)
changes; rank.py itself never re-derives these artifacts.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ranking_engine.precompute import main

if __name__ == "__main__":
    main()
