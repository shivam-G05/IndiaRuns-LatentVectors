#!/usr/bin/env python
"""Optional dashboard feature: LLM narrative explanation for one candidate.
Reads {"candidate": {...}, "score_breakdown": {...}, "question": "..."} as
JSON on stdin, prints {"explanation": "..."} or {"error": "..."} on stdout.
Never used by rank.py / the scored pipeline.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    payload = json.loads(sys.stdin.read())
    try:
        from ranking_engine.llm_explain import explain_candidate
        text = explain_candidate(
            payload.get("candidate", {}),
            payload.get("score_breakdown", {}),
            payload.get("question"),
        )
        print(json.dumps({"explanation": text}, ensure_ascii=False))
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"error": str(exc)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
