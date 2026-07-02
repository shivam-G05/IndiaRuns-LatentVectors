"""Optional, dashboard-only narrative explanation for a single candidate.

This is NOT part of the scored ranking pipeline (rank.py never imports this
module) — the submission spec forbids network/LLM calls during the ranking
step. This exists purely so a recruiter using the interactive dashboard can
ask "why this candidate?" in plain language, backed by the same facts the
template reasoning already used, phrased more conversationally by an LLM.

Degrades gracefully: if OPENAI_API_KEY isn't set, callers should catch the
ValueError and just fall back to the template reasoning.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
LLM_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini").strip()

_client: OpenAI | None = None


def get_openai_client() -> OpenAI:
    global _client
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is not set — the AI explain feature is disabled.")
    if _client is None:
        _client = OpenAI(api_key=OPENAI_API_KEY)
    return _client


SYSTEM_PROMPT = """You are helping a recruiter understand one ranked candidate for a Senior AI
Engineer role. You are given the candidate's real profile data and the score breakdown our
ranking system already computed. Explain, in 3-4 plain-language sentences, why this candidate
landed at this rank. Only reference facts present in the provided data — never invent skills,
employers, or numbers. Be honest about weaknesses as well as strengths."""


def explain_candidate(candidate: dict, score_breakdown: dict, question: str | None = None) -> str:
    client = get_openai_client()
    user_content = (
        "Candidate profile (JSON):\n"
        f"{candidate}\n\n"
        "Score breakdown our system computed (JSON):\n"
        f"{score_breakdown}\n\n"
        + (f"Recruiter's question: {question}\n" if question else "")
        + "Explain the ranking in plain language."
    )
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        temperature=0.4,
    )
    return response.choices[0].message.content or ""
