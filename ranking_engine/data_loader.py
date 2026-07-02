"""Streaming reader for the (large, ~490MB) candidates.jsonl file."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Iterator


def iter_candidates(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield one candidate dict at a time; never holds the whole file in memory.

    Supports both plain `.jsonl` and gzipped `.jsonl.gz`, matching what the
    hackathon bundle's README says the validator/tooling should accept.
    """
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_candidates(path: str | Path) -> list[dict[str, Any]]:
    return list(iter_candidates(path))


def load_candidate_lookup(path: str | Path) -> dict[str, dict[str, Any]]:
    """candidate_id -> full record, for detail lookups (e.g. the dashboard)."""
    return {c["candidate_id"]: c for c in iter_candidates(path)}
