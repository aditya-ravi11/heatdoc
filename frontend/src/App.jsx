/**
 * HeatDoc frontend: three views, no auth, no settings.
 *
 * Corpus  — documents with their measured scanned / born-digital badge.
 * Ask     — answer with inline citation chips; clicking one opens the source
 *           page image with the cited region boxed.
 * Results — the evaluation dashboard, read from results/*.csv.
 *
 * The citation chip is the point of the whole system, so it is the interaction
 * everything else is arranged around: a claim is only meaningful here if you
 * can see the pixels it came from.
 */

import { useEffect, useState } from 'react'
import { api } from './api'
import CorpusView from './views/CorpusView'
import AskView from './views/AskView'
import ResultsView from './views/ResultsView'

const TABS = [
  { id: 'ask', label: 'Ask' },
  { id: 'corpus', label: 'Corpus' },
  { id: 'results', label: 'Evaluation' },
]

export default function App() {
  const [tab, setTab] = useState('ask')
  const [health, setHealth] = useState(null)
  const [healthError, setHealthError] = useState(null)

  useEffect(() => {
    api.health().then(setHealth).catch((e) => setHealthError(e.message))
  }, [])

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto max-w-6xl px-6 py-4">
          <div className="flex items-baseline justify-between gap-4">
            <div>
              <h1 className="text-xl font-semibold tracking-tight">HeatDoc</h1>
              <p className="text-sm text-slate-500">
                Cited answers over Indian heatwave and disaster management documents
              </p>
            </div>
            <HealthBadge health={health} error={healthError} />
          </div>

          <nav className="mt-4 flex gap-1">
            {TABS.map((t) => (
              <button
                key={t.id}
                onClick={() => setTab(t.id)}
                className={`rounded-md px-3 py-1.5 text-sm font-medium transition ${
                  tab === t.id
                    ? 'bg-slate-900 text-white'
                    : 'text-slate-600 hover:bg-slate-100'
                }`}
              >
                {t.label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-6">
        {tab === 'ask' && <AskView />}
        {tab === 'corpus' && <CorpusView />}
        {tab === 'results' && <ResultsView />}
      </main>
    </div>
  )
}

function HealthBadge({ health, error }) {
  if (error) {
    return (
      <span className="rounded-full bg-red-50 px-3 py-1 text-xs font-medium text-red-700">
        backend unreachable
      </span>
    )
  }
  if (!health) {
    return <span className="text-xs text-slate-400">checking…</span>
  }

  const degraded = health.status !== 'ok'
  return (
    <div className="flex items-center gap-2 text-xs">
      {health.index_chunks != null && (
        <span className="rounded-full bg-slate-100 px-2.5 py-1 text-slate-600">
          {health.index_chunks.toLocaleString()} chunks
        </span>
      )}
      <span className="rounded-full bg-slate-100 px-2.5 py-1 text-slate-600">
        {health.llm_backend}
      </span>
      {!health.corrector_trained && (
        <span
          className="rounded-full bg-amber-50 px-2.5 py-1 font-medium text-amber-700"
          title="models/ocr_corrector is empty; stage 4 is inactive"
        >
          corrector untrained
        </span>
      )}
      <span
        className={`rounded-full px-2.5 py-1 font-medium ${
          degraded ? 'bg-amber-50 text-amber-700' : 'bg-emerald-50 text-emerald-700'
        }`}
        title={health.llm_error || health.index_error || ''}
      >
        {degraded ? 'degraded' : 'ready'}
      </span>
    </div>
  )
}
