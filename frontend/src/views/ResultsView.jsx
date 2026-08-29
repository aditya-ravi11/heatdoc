/**
 * Evaluation dashboard, read from results/ablations.csv and the figures.
 *
 * Skipped arms are shown with their reason rather than hidden, and a metric
 * with no data reads NOT AVAILABLE rather than 0. A dashboard that renders a
 * missing number as zero is worse than one that renders nothing: it looks like
 * a measurement.
 */

import { useEffect, useState } from 'react'
import { api } from '../api'

const RETRIEVAL_COLUMNS = [
  ['recall_at_1', 'R@1'],
  ['recall_at_5', 'R@5'],
  ['recall_at_10', 'R@10'],
  ['mrr', 'MRR'],
]

const ANSWER_COLUMNS = [
  ['numeric_match_mean', 'numeric'],
  ['citation_precision_mean', 'cite prec'],
  ['faithful_mean', 'faithful'],
  ['true_abstention_rate', 'true abst'],
  ['false_abstention_rate', 'false abst'],
]

export default function ResultsView() {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    api.metrics().then(setData).catch((e) => setError(e.message))
  }, [])

  if (error) {
    return <p className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">{error}</p>
  }
  if (!data) return <p className="text-sm text-slate-500">Loading results…</p>

  if (!data.available) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-6">
        <p className="font-medium">No evaluation results yet</p>
        <p className="mt-1 text-sm text-slate-600">Run the harness to populate this dashboard:</p>
        <pre className="mt-3 rounded bg-slate-900 px-3 py-2 text-xs text-slate-100">
          python -m eval.run_all
        </pre>
      </div>
    )
  }

  const arms = data.ablations || []
  const ok = arms.filter((a) => a.status === 'ok')
  const skipped = arms.filter((a) => a.status !== 'ok')
  const retrieval = ok.filter((a) => a.ablation?.startsWith('3') || a.ablation?.startsWith('4'))
  const generation = ok.filter((a) => !a.ablation?.startsWith('3') && !a.ablation?.startsWith('4'))
  const card = data.run_card

  return (
    <div className="space-y-5">
      {card && (
        <div className="flex flex-wrap gap-5 rounded-lg border border-slate-200 bg-white p-4 text-sm">
          <Meta label="gold questions" value={`${card.gold_items} (${card.answerable} answerable)`} />
          <Meta label="index" value={`${card.index_chunks} chunks`} />
          <Meta label="commit" value={<span className="font-mono text-xs">{String(card.git_commit).slice(0, 7)}</span>} />
          <Meta label="seed" value={card.seed} />
          <Meta label="wall clock" value={`${card.wall_clock_s}s`} />
        </div>
      )}

      {retrieval.length > 0 && (
        <Section title="Ablations 3 and 4 — retrieval" note="No LLM involved; retrieval metrics only.">
          <Table arms={retrieval} columns={RETRIEVAL_COLUMNS} />
        </Section>
      )}

      {generation.length > 0 && (
        <Section
          title="Ablations 2, 5 and 6 — generation"
          note={
            generation.some((a) => a.judge_self_graded === 'True')
              ? 'Faithfulness was judged by the same model that produced the answers; treat it as indicative, not independent.'
              : undefined
          }
        >
          <Table arms={generation} columns={[...RETRIEVAL_COLUMNS, ...ANSWER_COLUMNS]} />
        </Section>
      )}

      {skipped.length > 0 && (
        <Section title="Skipped arms" note="Recorded, never imputed.">
          <ul className="space-y-1.5">
            {skipped.map((a) => (
              <li key={a.arm} className="flex flex-wrap gap-2 text-sm">
                <span className="font-mono text-slate-700">{a.arm}</span>
                <span className="text-slate-500">{a.status}</span>
              </li>
            ))}
          </ul>
        </Section>
      )}

      <OcrPanel ocr={data.ocr_metrics} />

      {data.figures?.length > 0 && (
        <Section title="Figures">
          <div className="grid gap-4 sm:grid-cols-2">
            {data.figures.map((name) => (
              <figure key={name} className="overflow-hidden rounded border border-slate-200">
                <img src={api.figureUrl(name)} alt={name} className="w-full" />
                <figcaption className="border-t border-slate-100 px-3 py-1.5 font-mono text-[11px] text-slate-500">
                  {name}
                </figcaption>
              </figure>
            ))}
          </div>
        </Section>
      )}
    </div>
  )
}

function Meta({ label, value }) {
  return (
    <div>
      <p className="text-xs uppercase tracking-wide text-slate-400">{label}</p>
      <p className="font-medium text-slate-800">{value}</p>
    </div>
  )
}

function Section({ title, note, children }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white p-4">
      <h2 className="text-sm font-semibold text-slate-800">{title}</h2>
      {note && <p className="mt-0.5 text-xs text-slate-500">{note}</p>}
      <div className="mt-3">{children}</div>
    </div>
  )
}

function Table({ arms, columns }) {
  const present = columns.filter(([key]) => arms.some((a) => a[key] !== '' && a[key] != null))

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead className="text-left text-xs uppercase tracking-wide text-slate-500">
          <tr>
            <th className="py-2 pr-4 font-medium">Arm</th>
            {present.map(([, label]) => (
              <th key={label} className="px-2 py-2 text-right font-medium">{label}</th>
            ))}
            <th className="px-2 py-2 text-right font-medium">p50 ms</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100">
          {arms.map((a) => (
            <tr key={a.arm}>
              <td className="py-2 pr-4">
                <p className="font-mono text-xs text-slate-800">{a.arm}</p>
                {a.note && <p className="text-xs text-slate-400">{a.note}</p>}
              </td>
              {present.map(([key]) => (
                <td key={key} className="px-2 py-2 text-right tabular-nums text-slate-700">
                  <Cell value={a[key]} />
                </td>
              ))}
              <td className="px-2 py-2 text-right tabular-nums text-slate-500">
                {a.total_ms_median ? Math.round(Number(a.total_ms_median))
                  : a.retrieve_ms_median ? Math.round(Number(a.retrieve_ms_median))
                  : '—'}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function Cell({ value }) {
  if (value === '' || value == null) {
    return <span className="text-xs text-slate-300">n/a</span>
  }
  const n = Number(value)
  if (Number.isNaN(n)) return <span>{String(value)}</span>
  return <span>{n.toFixed(3)}</span>
}

function OcrPanel({ ocr }) {
  if (!ocr) return null

  if (ocr.status !== 'ok') {
    return (
      <Section title="OCR error rate">
        <div className="rounded border border-amber-200 bg-amber-50 p-3">
          <p className="text-sm font-semibold text-amber-900">NOT AVAILABLE</p>
          <p className="mt-1 text-xs text-amber-800">{ocr.reason}</p>
        </div>
      </Section>
    )
  }

  return (
    <Section title={`OCR error rate — ${ocr.n_pages} hand-transcribed pages`}>
      <div className="flex flex-wrap gap-6 text-sm">
        <Meta label="CER raw" value={ocr.cer_raw_mean?.toFixed(4)} />
        <Meta
          label="CER corrected"
          value={ocr.cer_corrected_mean != null ? ocr.cer_corrected_mean.toFixed(4) : 'n/a'}
        />
        <Meta label="WER raw" value={ocr.wer_raw_mean?.toFixed(4)} />
        <Meta
          label="WER corrected"
          value={ocr.wer_corrected_mean != null ? ocr.wer_corrected_mean.toFixed(4) : 'n/a'}
        />
      </div>
      {ocr.corrected && <p className="mt-2 text-xs text-amber-700">{ocr.corrected}</p>}
    </Section>
  )
}
