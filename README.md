# Redrob Candidate Ranker — India Runs 2026, Data & AI Challenge

Ranks candidates for the released "Senior AI Engineer" JD by *understanding*
their profile — career history, skills, and platform behavior — not by
counting keyword hits. Built for the "Intelligent Candidate Discovery &
Ranking Challenge."

Two things live in this repo:

1. **`rank.py`** — the scored, compute-constrained pipeline. No network, no
   GPU, runs in seconds once its precomputed inputs exist.
2. **`backend/` + `frontend/`** — an optional recruiter dashboard (Node/Express
   + React) to browse the shortlist, inspect a candidate's full profile, paste
   in an alternate JD and re-rank, and (optionally, if you supply an OpenAI
   key) ask an LLM to explain a specific rank in plain language. This is a demo
   convenience layer, not part of the scored submission.

## How the ranking actually works

`ranking_engine/` is the whole engine:

| Module | What it does |
|---|---|
| `jd_profile.py` | Hand-curated, structured reading of the JD (required/nice-to-have skill *groups*, experience band, location preferences, explicit disqualifiers pulled from the JD's "things we do NOT want" section). This exists because the ranking step can't call an LLM to re-derive it every run. |
| `features.py` | Per-candidate scoring: skill-group matching (with a duration/endorsement "trust" discount — an "expert" skill used for 0 months scores low, directly countering keyword stuffing), career fit (experience-band curve + rule penalties for the JD's stated disqualifiers: pure-research-only, recent-LangChain-only "AI experience", stale management roles, services-only background, job-hopping), location fit, and a behavioral modifier built from the 23 `redrob_signals` (recency, response rate, notice period, GitHub activity, etc.) |
| `honeypot.py` | Rule-based detection of the dataset's "subtly impossible" honeypot profiles: career-date math that doesn't add up, total job tenure exceeding stated years of experience, concurrent "current" roles, "expert" skills claimed after ~0 months, career starting before the candidate's own education ends. Flagged profiles are crushed (×0.02), not deleted, so the mechanism stays inspectable. |
| `embeddings.py` | Local `sentence-transformers` model (`paraphrase-MiniLM-L3-v2`, CPU) for semantic similarity between the JD and each candidate's profile text — this is what catches a candidate whose career history clearly shows they *built* a recommendation system, even if their skills list never says "RAG" or "vector database." |
| `scorer.py` | Combines the four component scores into one composite, applies the behavioral modifier, then the honeypot penalty. |
| `reasoning.py` | Template-based, fact-grounded reasoning strings — every fact inserted comes straight from the candidate record, so it can't hallucinate a skill or company that isn't there. |
| `precompute.py` | The one step allowed to exceed the 5-minute budget (see spec section 10.3): walks all 100K candidates once, computes every feature, embeds each candidate's profile text, and writes two artifacts under `data/processed/`. |
| `pipeline.py` | What `rank.py` actually calls: loads the precomputed artifacts, embeds the (single) JD text, scores everyone, returns the top 100. |

**Why a composite instead of one model:** the JD explicitly says the "right
answer" isn't "the most AI keywords" — it's the gap between what the JD says
and what it means. A pure embedding similarity score can still be fooled by a
verbose profile; a pure rule engine can't generalize to a Tier-5 candidate who
describes their work in different words than the JD. Blending both, and
layering the behavioral modifier and honeypot filter on top, is the closest
approximation to "how a great recruiter would actually read a profile" this
build could get to in the time available.

## Setup

```bash
cd IndiaRuns
python -m venv .venv
./.venv/Scripts/activate        # Windows; use `source .venv/bin/activate` on macOS/Linux
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only wheel, much smaller/faster than the default
```

Place the hackathon bundle's `candidates.jsonl` at `data/raw/candidates.jsonl`
(already there if you're running this from the build machine).

## Reproducing the submission

```bash
# 1. Pre-compute candidate features + embeddings (one-time, ~60-70 min on a
#    12-core CPU laptop for the full 100K candidates — this is the step the
#    spec allows to exceed 5 minutes; see submission_spec.md section 10.3).
python scripts/run_precompute.py --candidates ./data/raw/candidates.jsonl

# 2. Produce the scored submission CSV (this is the actual reproduce_command —
#    no network, no GPU, completes in well under 5 minutes on CPU).
python rank.py --candidates ./data/raw/candidates.jsonl --out ./output/submission.csv

# 3. Validate the format locally before submitting.
python validate_submission.py ./output/submission.csv
```

Re-run step 1 only when `candidates.jsonl` or `ranking_engine/jd_profile.py`
changes. `rank.py` never re-parses the raw 100K-row file — it only reads the
parquet/npy artifacts step 1 produces, which is what keeps it inside the
compute budget.

## Running the dashboard (optional, for exploring the results)

The dashboard reads `output/submission.csv` plus a small JSON of full profile
detail for just those 100 candidates — it never touches the raw 100K-row file.

```bash
# after rank.py has produced output/submission.csv:
python scripts/export_shortlist_details.py \
  --submission output/submission.csv \
  --candidates data/raw/candidates.jsonl \
  --out output/shortlist_details.json

cd backend && npm install && npm run dev     # http://localhost:4000
cd ../frontend && npm install && npm run dev # http://localhost:5173
```

Open http://localhost:5173. You'll see the ranked shortlist with live scores
and reasoning, and can click any row for the full profile (career history,
skills, Redrob signals). The "show/edit job description" panel lets you paste
in a different JD and re-rank the same 100K-candidate pool against it — this
calls `scripts/rank_json.py`, which reuses the exact same scoring code as
`rank.py`, just against a different query text.

If you put an `OPENAI_API_KEY` in `IndiaRuns/.env`, each candidate's detail
panel gets an "Explain this ranking with AI" button that asks an LLM to
narrate the already-computed score breakdown in plain language. This is
strictly a dashboard convenience — `rank.py` never imports this code path, so
it makes zero difference to compute-constraint compliance.

### Deploying the frontend as a static site

`frontend/src/App.jsx` calls `/api/...` as relative paths. In dev, Vite's
proxy (`frontend/vite.config.js`) forwards those to `localhost:4000` — but a
static production build has no proxy, so relative calls would 404 against
whatever host is serving the static files. Set **`VITE_API_BASE_URL`** to
your publicly-reachable backend URL before building:

```bash
# in your static host's dashboard (Netlify/Vercel/etc.), set the env var:
VITE_API_BASE_URL=https://your-backend-host.example.com

# or locally, before building:
VITE_API_BASE_URL=https://your-backend-host.example.com npm run build
```

See `frontend/.env.example`. The backend itself (`backend/`) is a stateful
Node process that spawns Python and reads local data files — it isn't a fit
for static hosting and needs a real Node host (Render, Railway, Fly.io, a
VPS, etc.) with `IndiaRuns/.venv`, `data/processed/`, and `output/` present.
The backend already sets `cors({})` (allow all origins), so no CORS config
is needed on that side once it's deployed.

## Repo layout

```
IndiaRuns/
  rank.py                    # scored reproduce_command entrypoint
  validate_submission.py     # organizer-provided format validator
  submission_metadata.yaml   # portal metadata (fill in TODOs before submitting)
  ranking_engine/            # the actual ranking engine (see table above)
  scripts/                   # precompute runner, JSON re-rank bridge, dashboard helpers
  data/
    raw/                     # candidates.jsonl + bundle docs (gitignored, organizer-provided)
    processed/                # precomputed features.parquet + embeddings.npy (gitignored, regenerate via scripts/run_precompute.py)
  output/                    # submission.csv + shortlist_details.json (generated, gitignored)
  backend/                   # Express API for the dashboard
  frontend/                  # React (Vite) dashboard
```

## Honesty about limitations

- The honeypot detector is rule-based over the fields the schema actually
  exposes (dates, durations, proficiency, endorsements) — there's no ground
  truth to validate its recall against, so it's a best-effort internal-
  consistency check, not a guarantee of catching every planted honeypot.
- The JD understanding in `jd_profile.py` is a human reading of the JD, not a
  live LLM extraction — intentional, given the no-network-during-ranking
  constraint, but it means a materially different JD needs a human (or the
  dashboard's `build_dynamic_jd_profile` fallback) to re-curate the skill
  taxonomy for best results.
