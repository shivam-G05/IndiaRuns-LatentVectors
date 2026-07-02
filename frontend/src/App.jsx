import { useEffect, useMemo, useState } from 'react'
import './App.css'

// In dev, this is empty and Vite's proxy (vite.config.js) forwards /api/* to
// the local backend. In a static production build there is no proxy, so
// VITE_API_BASE_URL must point at wherever the backend is actually hosted
// (e.g. https://your-backend.onrender.com) — set it in your static host's
// environment variables before building/deploying.
const API_BASE = import.meta.env.VITE_API_BASE_URL || ''

const fmtPct = (v) => (v == null ? '—' : `${Math.round(v * 100)}%`)

function ScoreBar({ score }) {
  const pct = Math.max(0, Math.min(100, score * 100))
  return (
    <div className="score-bar">
      <div className="score-bar-fill" style={{ width: `${pct}%` }} />
      <span className="score-bar-label">{score.toFixed(3)}</span>
    </div>
  )
}

function CandidateRow({ row, onSelect, isSelected }) {
  return (
    <tr className={isSelected ? 'row-selected' : ''} onClick={() => onSelect(row.candidate_id)}>
      <td className="col-rank">{row.rank}</td>
      <td className="col-id">{row.candidate_id}</td>
      <td className="col-title">
        {row.profile?.current_title || '—'}
        <div className="sub">{row.profile ? `${row.profile.years_of_experience} yrs · ${row.profile.location}` : ''}</div>
      </td>
      <td className="col-score"><ScoreBar score={Number(row.score)} /></td>
      <td className="col-reasoning">{row.reasoning}</td>
    </tr>
  )
}

function DetailPanel({ candidateId, onClose }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  const [explanation, setExplanation] = useState(null)
  const [explaining, setExplaining] = useState(false)

  useEffect(() => {
    setData(null); setError(null); setExplanation(null)
    if (!candidateId) return
    fetch(`${API_BASE}/api/candidates/${candidateId}`)
      .then((r) => r.json())
      .then((d) => (d.candidate ? setData(d) : setError(d.message || 'Not found')))
      .catch((e) => setError(e.message))
  }, [candidateId])

  if (!candidateId) return null

  const askAI = async () => {
    setExplaining(true)
    try {
      const r = await fetch(`${API_BASE}/api/candidates/${candidateId}/explain`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}',
      })
      const d = await r.json()
      setExplanation(d.explanation || d.message || 'No explanation available.')
    } catch (e) {
      setExplanation(`Failed: ${e.message}`)
    } finally {
      setExplaining(false)
    }
  }

  return (
    <div className="detail-panel">
      <button className="close-btn" onClick={onClose}>× close</button>
      {error && <p className="error">{error}</p>}
      {data && (
        <>
          <h3>{data.candidate.profile.anonymized_name} — {data.candidate.profile.current_title}</h3>
          <p className="headline">{data.candidate.profile.headline}</p>
          <p>{data.candidate.profile.summary}</p>
          <div className="grid-2">
            <div>
              <h4>Career history</h4>
              {data.candidate.career_history.map((r, i) => (
                <div key={i} className="career-item">
                  <strong>{r.title}</strong> @ {r.company} ({r.start_date} → {r.end_date || 'present'})
                  <p>{r.description}</p>
                </div>
              ))}
            </div>
            <div>
              <h4>Redrob signals</h4>
              <ul className="signals-list">
                <li>Response rate: {fmtPct(data.candidate.redrob_signals.recruiter_response_rate)}</li>
                <li>Notice period: {data.candidate.redrob_signals.notice_period_days} days</li>
                <li>Last active: {data.candidate.redrob_signals.last_active_date}</li>
                <li>Open to work: {data.candidate.redrob_signals.open_to_work_flag ? 'Yes' : 'No'}</li>
                <li>GitHub activity: {data.candidate.redrob_signals.github_activity_score}</li>
              </ul>
              <h4>Skills</h4>
              <div className="skills-chips">
                {data.candidate.skills.map((s, i) => (
                  <span className="chip" key={i}>{s.name} · {s.proficiency}</span>
                ))}
              </div>
            </div>
          </div>
          <div className="ai-explain">
            <button onClick={askAI} disabled={explaining}>
              {explaining ? 'Asking AI…' : 'Explain this ranking with AI'}
            </button>
            {explanation && <p className="explanation">{explanation}</p>}
          </div>
        </>
      )}
    </div>
  )
}

export default function App() {
  const [shortlist, setShortlist] = useState([])
  const [stats, setStats] = useState(null)
  const [jd, setJd] = useState(null)
  const [customJd, setCustomJd] = useState('')
  const [selected, setSelected] = useState(null)
  const [loading, setLoading] = useState(true)
  const [reranking, setReranking] = useState(false)
  const [error, setError] = useState(null)
  const [showJdEditor, setShowJdEditor] = useState(false)

  useEffect(() => {
    Promise.all([
      fetch(`${API_BASE}/api/shortlist`).then((r) => r.json()),
      fetch(`${API_BASE}/api/stats`).then((r) => r.json()),
      fetch(`${API_BASE}/api/jd`).then((r) => r.json()),
    ])
      .then(([sl, st, jdInfo]) => {
        setShortlist(sl.shortlist || [])
        setStats(st)
        setJd(jdInfo)
        setCustomJd(jdInfo.query_text || '')
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  const rerank = async () => {
    setReranking(true)
    setError(null)
    try {
      const r = await fetch(`${API_BASE}/api/rank`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ jd_text: customJd }),
      })
      const d = await r.json()
      if (!r.ok) throw new Error(d.error || d.message)
      setShortlist(d.shortlist || [])
      setSelected(null)
    } catch (e) {
      setError(e.message)
    } finally {
      setReranking(false)
    }
  }

  const honeypotBadge = useMemo(() => {
    if (!stats?.total_candidates) return null
    return `${stats.honeypots_flagged} honeypots flagged / ${stats.total_candidates} candidates (${stats.honeypot_rate_pct}%)`
  }, [stats])

  return (
    <div className="app">
      <header>
        <h1>Redrob Candidate Ranker</h1>
        <p className="tagline">Hybrid semantic + rule-based ranking for the Senior AI Engineer JD — not a keyword filter.</p>
        {stats && (
          <div className="stats-bar">
            <span>{stats.total_candidates?.toLocaleString()} candidates scored</span>
            {honeypotBadge && <span>{honeypotBadge}</span>}
          </div>
        )}
      </header>

      <section className="jd-panel">
        <button className="link-btn" onClick={() => setShowJdEditor((s) => !s)}>
          {showJdEditor ? 'Hide' : 'Show'} / edit job description
        </button>
        {showJdEditor && (
          <div className="jd-editor">
            <textarea value={customJd} onChange={(e) => setCustomJd(e.target.value)} rows={8} />
            <button onClick={rerank} disabled={reranking}>
              {reranking ? 'Re-ranking…' : 'Re-rank top 100 against this JD'}
            </button>
          </div>
        )}
      </section>

      {error && <p className="error">{error}</p>}

      <div className="main-layout">
        <div className="table-wrap">
          {loading ? (
            <p>Loading shortlist…</p>
          ) : (
            <table>
              <thead>
                <tr>
                  <th>#</th><th>ID</th><th>Title</th><th>Score</th><th>Reasoning</th>
                </tr>
              </thead>
              <tbody>
                {shortlist.map((row) => (
                  <CandidateRow
                    key={row.candidate_id}
                    row={row}
                    onSelect={setSelected}
                    isSelected={selected === row.candidate_id}
                  />
                ))}
              </tbody>
            </table>
          )}
        </div>
        <DetailPanel candidateId={selected} onClose={() => setSelected(null)} />
      </div>
    </div>
  )
}
