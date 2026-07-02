const fs = require('fs');
const path = require('path');
const { parse } = require('csv-parse/sync');
const { runPythonJSON, REPO_ROOT } = require('../services/pythonBridge');

// Python-backed interactive features (custom-JD re-rank, AI explain) need
// torch/sentence-transformers/the 150MB embeddings file — too heavy for a
// free-tier instance. Off by default; set ENABLE_PYTHON_FEATURES=true only
// where Python + IndiaRuns/.venv + data/processed/ are actually set up
// (e.g. running locally, or a paid host with enough RAM/disk).
const PYTHON_FEATURES_ENABLED = process.env.ENABLE_PYTHON_FEATURES === 'true';

const SUBMISSION_CSV = path.join(REPO_ROOT, 'output', 'submission.csv');
const SHORTLIST_DETAILS = path.join(REPO_ROOT, 'output', 'shortlist_details.json');
const JD_INFO = path.join(REPO_ROOT, 'output', 'jd_info.json');
const STATS_INFO = path.join(REPO_ROOT, 'output', 'stats.json');

function readSubmission() {
    if (!fs.existsSync(SUBMISSION_CSV)) return [];
    const raw = fs.readFileSync(SUBMISSION_CSV, 'utf-8');
    return parse(raw, { columns: true, skip_empty_lines: true });
}

function readShortlistDetails() {
    if (!fs.existsSync(SHORTLIST_DETAILS)) return {};
    return JSON.parse(fs.readFileSync(SHORTLIST_DETAILS, 'utf-8'));
}

function readStaticJSON(filePath, fallback) {
    if (!fs.existsSync(filePath)) return fallback;
    return JSON.parse(fs.readFileSync(filePath, 'utf-8'));
}

async function getShortlist(req, res) {
    try {
        const rows = readSubmission();
        const details = readShortlistDetails();
        const merged = rows.map((row) => ({
            ...row,
            rank: Number(row.rank),
            score: Number(row.score),
            profile: details[row.candidate_id]?.profile || null,
        }));
        res.status(200).json({ count: merged.length, shortlist: merged });
    } catch (error) {
        res.status(500).json({ message: 'Failed to load shortlist', error: error.message });
    }
}

async function getCandidate(req, res) {
    try {
        const details = readShortlistDetails();
        const candidate = details[req.params.id];
        if (!candidate) {
            return res.status(404).json({ message: `Candidate ${req.params.id} not found in current shortlist` });
        }
        const rows = readSubmission();
        const rankRow = rows.find((r) => r.candidate_id === req.params.id);
        res.status(200).json({ candidate, rank: rankRow || null });
    } catch (error) {
        res.status(500).json({ message: 'Failed to load candidate', error: error.message });
    }
}

async function getJD(req, res) {
    // Static snapshot committed to output/jd_info.json — no Python needed to
    // serve it. Regenerate with `python scripts/jd_info.py > output/jd_info.json`
    // if ranking_engine/jd_profile.py changes.
    const jd = readStaticJSON(JD_INFO, null);
    if (!jd) return res.status(503).json({ message: 'JD info not available in this deployment' });
    res.status(200).json(jd);
}

async function getStats(req, res) {
    // Static snapshot committed to output/stats.json — see getJD note.
    const stats = readStaticJSON(STATS_INFO, { features_ready: false });
    res.status(200).json(stats);
}

async function rerank(req, res) {
    if (!PYTHON_FEATURES_ENABLED) {
        return res.status(501).json({
            message: 'Custom-JD re-ranking is disabled on this deployment (needs a full Python + embeddings setup). Run the dashboard locally to use this — see README.',
        });
    }
    try {
        const jdText = (req.body && req.body.jd_text) || '';
        const ranked = await runPythonJSON('scripts/rank_json.py', [], {
            timeoutMs: 120000,
            input: jdText,
        });
        res.status(200).json({ count: ranked.length, shortlist: ranked });
    } catch (error) {
        res.status(500).json({ message: 'Re-ranking failed', error: error.message });
    }
}

async function explainCandidate(req, res) {
    if (!PYTHON_FEATURES_ENABLED) {
        return res.status(501).json({
            message: 'AI explain is disabled on this deployment. Run the dashboard locally with an OPENAI_API_KEY to use this — see README.',
        });
    }
    try {
        const details = readShortlistDetails();
        const candidate = details[req.params.id];
        if (!candidate) {
            return res.status(404).json({ message: `Candidate ${req.params.id} not found in current shortlist` });
        }
        const rows = readSubmission();
        const rankRow = rows.find((r) => r.candidate_id === req.params.id) || {};

        const payload = JSON.stringify({
            candidate,
            score_breakdown: rankRow,
            question: (req.body && req.body.question) || null,
        });
        const result = await runPythonJSON('scripts/explain_candidate.py', [], {
            timeoutMs: 60000,
            input: payload,
        });
        if (result.error) {
            return res.status(503).json({ message: 'AI explain unavailable', error: result.error });
        }
        res.status(200).json(result);
    } catch (error) {
        res.status(500).json({ message: 'Explain failed', error: error.message });
    }
}

module.exports = { getShortlist, getCandidate, getJD, getStats, rerank, explainCandidate };
