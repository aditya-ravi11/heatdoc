/**
 * Ask view: question, cited answer, and the page image behind each citation.
 *
 * An abstention is rendered as a first-class result, not an error. The system
 * refusing to answer because the evidence is weak or the OCR is unreliable is
 * correct behaviour, and presenting it as a failure would train the user to
 * distrust exactly the response that protects them.
 */

import { useState } from 'react'
import { api } from '../api'
import PageViewer from '../components/PageViewer'

const EXAMPLES = [
  'What is the heat wave criterion for coastal areas in India?',
  'What are the four colour codes in the IMD heat alert system?',
  'What is the recommended first aid for heat cramps?',
  'What is the heat wave threshold for Reykjavik, Iceland?',
]

export default function AskView() {
  const [question, setQuestion] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [openCitation, setOpenCitation] = useState(null)

  const [mode, setMode] = useState('ask')
  const [district, setDistrict] = useState('Ahmedabad')
  const [temp, setTemp] = useState(44)

  async function submit(e) {
    e?.preventDefault()
    const q = question.trim()
    if (mode === 'ask' && !q) return

    setLoading(true)
    setError(null)
    setResult(null)
    setOpenCitation(null)
    try {
      const payload =
        mode === 'ask' ? await api.ask(q) : await api.advisory(district, Number(temp))
      setResult(payload)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="space-y-5">
      <div className="flex gap-1">
        {['ask', 'advisory'].map((m) => (
          <button
            key={m}
            onClick={() => { setMode(m); setResult(null); setError(null) }}
            className={`rounded-md px-3 py-1.5 text-sm font-medium ${
              mode === m ? 'bg-white shadow-sm ring-1 ring-slate-200' : 'text-slate-500'
            }`}
          >
            {m === 'ask' ? 'Question' : 'Advisory draft'}
          </button>
        ))}
      </div>

      <form onSubmit={submit} className="rounded-lg border border-slate-200 bg-white p-4">
        {mode === 'ask' ? (
          <>
            <textarea
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) submit(e) }}
              rows={2}
              placeholder="Ask about heat wave thresholds, alerts, or health guidance…"
              className="w-full resize-none rounded-md border border-slate-200 px-3 py-2 text-sm
                         focus:border-slate-400 focus:outline-none"
            />
            <div className="mt-2 flex flex-wrap gap-1.5">
              {EXAMPLES.map((ex) => (
                <button
                  key={ex}
                  type="button"
                  onClick={() => setQuestion(ex)}
                  className="rounded-full bg-slate-100 px-2.5 py-1 text-xs text-slate-600
                             hover:bg-slate-200"
                >
                  {ex.length > 52 ? `${ex.slice(0, 52)}…` : ex}
                </button>
              ))}
            </div>
          </>
        ) : (
          <div className="flex flex-wrap items-end gap-3">
            <label className="text-sm">
              <span className="mb-1 block text-slate-600">District</span>
              <input
                value={district}
                onChange={(e) => setDistrict(e.target.value)}
                className="rounded-md border border-slate-200 px-3 py-2 text-sm
                           focus:border-slate-400 focus:outline-none"
              />
            </label>
            <label className="text-sm">
              <span className="mb-1 block text-slate-600">Forecast max (°C)</span>
              <input
                type="number"
                step="0.5"
                value={temp}
                onChange={(e) => setTemp(e.target.value)}
                className="w-32 rounded-md border border-slate-200 px-3 py-2 text-sm
                           focus:border-slate-400 focus:outline-none"
              />
            </label>
          </div>
        )}

        <div className="mt-3 flex items-center gap-3">
          <button
            type="submit"
            disabled={loading}
            className="rounded-md bg-slate-900 px-4 py-2 text-sm font-medium text-white
                       hover:bg-slate-800 disabled:opacity-50"
          >
            {loading ? 'Working…' : mode === 'ask' ? 'Ask' : 'Draft advisory'}
          </button>
          {loading && (
            <span className="text-xs text-slate-500">
              local model, typically 20–40s
            </span>
          )}
        </div>
      </form>

      {error && (
        <div className="rounded-lg border border-red-200 bg-red-50 p-4">
          <p className="text-sm font-medium text-red-800">Request failed</p>
          <pre className="mt-1 whitespace-pre-wrap text-xs text-red-700">{error}</pre>
        </div>
      )}

      {result && (
        <Answer result={result} onOpenCitation={setOpenCitation} />
      )}

      {openCitation && (
        <PageViewer citation={openCitation} onClose={() => setOpenCitation(null)} />
      )}
    </div>
  )
}

function Answer({ result, onOpenCitation }) {
  if (result.abstained) return <Abstention result={result} />

  const byId = new Map((result.citations || []).map((c) => [c.evidence_id, c]))

  return (
    <div className="space-y-4">
      <div className="rounded-lg border border-slate-200 bg-white p-5">
        <p className="text-[15px] leading-relaxed">{result.answer}</p>

        <div className="mt-4 space-y-2 border-t border-slate-100 pt-3">
          <p className="text-xs font-medium uppercase tracking-wide text-slate-400">
            Claims and their evidence
          </p>
          {(result.claims || []).map((claim, i) => (
            <div key={i} className="text-sm">
              <span className="text-slate-700">{claim.text}</span>{' '}
              {claim.evidence_ids.map((id) => {
                const c = byId.get(id)
                if (!c) return null
                return <CitationChip key={id} citation={c} onClick={() => onOpenCitation(c)} />
              })}
            </div>
          ))}
        </div>
      </div>

      <VerificationPanel verification={result.verification} />
      <EvidencePanel evidence={result.evidence} timings={result.timings_ms} />
    </div>
  )
}

function CitationChip({ citation, onClick }) {
  const lowConf = citation.route === 'ocr' && citation.mean_conf < 65
  return (
    <button
      onClick={onClick}
      title={`${citation.doc_id} p${citation.page_number} — click to see the source region`}
      className={`ml-0.5 inline-flex items-center gap-1 rounded px-1.5 py-0.5 align-baseline
                  text-xs font-medium transition ${
                    lowConf
                      ? 'bg-amber-100 text-amber-800 hover:bg-amber-200'
                      : 'bg-sky-100 text-sky-800 hover:bg-sky-200'
                  }`}
    >
      [{citation.evidence_id}]
      {citation.route === 'ocr' && (
        <span className="opacity-70">OCR {Math.round(citation.mean_conf)}%</span>
      )}
    </button>
  )
}

function Abstention({ result }) {
  return (
    <div className="rounded-lg border border-amber-200 bg-amber-50 p-5">
      <div className="flex items-center gap-2">
        <span className="rounded bg-amber-200 px-2 py-0.5 text-xs font-semibold text-amber-900">
          ABSTAINED
        </span>
        <span className="font-mono text-xs text-amber-800">{result.abstain_reason}</span>
      </div>
      <p className="mt-2 text-sm text-amber-900">{result.reason}</p>
      <p className="mt-3 text-xs text-amber-700">
        The system declined rather than guessing. On this corpus a wrong temperature
        threshold is more harmful than no answer.
      </p>
      {result.evidence?.length > 0 && (
        <p className="mt-2 text-xs text-amber-700">
          {result.evidence.length} chunks were retrieved but did not meet the evidence bar.
        </p>
      )}
    </div>
  )
}

function VerificationPanel({ verification }) {
  if (!verification || Object.keys(verification).length === 0) return null

  if (verification.enabled === false) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-3 text-xs text-slate-500">
        Verification disabled — claims are shown exactly as the model produced them.
      </div>
    )
  }

  const rejected = (verification.verdicts || []).filter((v) => !v.supported)
  return (
    <div className="rounded-lg border border-slate-200 bg-white p-4">
      <div className="flex items-center justify-between">
        <p className="text-xs font-medium uppercase tracking-wide text-slate-400">
          Verification
        </p>
        <span className="text-xs text-slate-500">
          {verification.claims_supported}/{verification.claims_in} claims supported ·{' '}
          <span className="font-mono">{verification.action}</span>
        </span>
      </div>
      {rejected.length > 0 && (
        <ul className="mt-2 space-y-1.5">
          {rejected.map((v, i) => (
            <li key={i} className="rounded bg-red-50 p-2 text-xs text-red-800">
              <span className="line-through opacity-70">{v.text}</span>
              <span className="mt-0.5 block font-medium">{v.reason}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

function EvidencePanel({ evidence, timings }) {
  const [open, setOpen] = useState(false)
  if (!evidence?.length) return null

  return (
    <div className="rounded-lg border border-slate-200 bg-white">
      <button
        onClick={() => setOpen(!open)}
        className="flex w-full items-center justify-between px-4 py-3 text-left"
      >
        <span className="text-xs font-medium uppercase tracking-wide text-slate-400">
          Retrieved evidence ({evidence.length})
        </span>
        <span className="text-xs text-slate-400">{open ? 'hide' : 'show'}</span>
      </button>

      {open && (
        <div className="space-y-2 border-t border-slate-100 px-4 py-3">
          {evidence.map((e, i) => (
            <div key={e.chunk_id} className="rounded border border-slate-100 p-2.5">
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="font-mono text-slate-400">[{i + 1}]</span>
                <span className="font-medium text-slate-700">
                  {e.doc_id} p{e.page_number}
                </span>
                <span
                  className={`rounded px-1.5 py-0.5 ${
                    e.route === 'ocr'
                      ? 'bg-amber-100 text-amber-800'
                      : 'bg-slate-100 text-slate-600'
                  }`}
                >
                  {e.route}
                </span>
                {e.route === 'ocr' && (
                  <span className="text-slate-500">
                    conf {Math.round(e.mean_conf)}% / min {Math.round(e.min_conf)}%
                  </span>
                )}
                <span className="text-slate-400">score {e.score?.toFixed(3)}</span>
                {e.conf_penalised && (
                  <span className="rounded bg-red-100 px-1.5 py-0.5 text-red-700">
                    confidence-gated
                  </span>
                )}
              </div>
              {e.heading && (
                <p className="mt-1 text-xs font-medium text-slate-500">{e.heading}</p>
              )}
            </div>
          ))}
          {timings && (
            <p className="pt-1 font-mono text-[11px] text-slate-400">
              {Object.entries(timings)
                .map(([k, v]) => `${k}=${Math.round(v)}ms`)
                .join('  ')}
            </p>
          )}
        </div>
      )}
    </div>
  )
}
