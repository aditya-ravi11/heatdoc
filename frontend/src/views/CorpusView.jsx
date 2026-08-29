/**
 * Corpus view: what is indexed, and how each document was actually read.
 *
 * The scanned / born-digital badge is measured, not asserted: it comes from how
 * many pages the router actually sent to OCR. Documents are frequently mixed --
 * a born-digital report with scanned annexures — so the per-page OCR fraction
 * is shown alongside the badge rather than collapsing it to a binary.
 */

import { useEffect, useState } from 'react'
import { api } from '../api'

export default function CorpusView() {
  const [docs, setDocs] = useState(null)
  const [error, setError] = useState(null)
  const [expanded, setExpanded] = useState(null)
  const [detail, setDetail] = useState(null)
  const [uploading, setUploading] = useState(false)
  const [jobs, setJobs] = useState([])

  useEffect(() => { refresh() }, [])

  function refresh() {
    api.documents().then(setDocs).catch((e) => setError(e.message))
  }

  // Poll while any ingestion is in flight; a scanned document takes minutes.
  useEffect(() => {
    if (!jobs.some((j) => j.status === 'running' || j.status === 'queued')) return
    const timer = setInterval(async () => {
      try {
        const current = await api.jobs()
        setJobs(current)
        if (current.every((j) => j.status === 'done' || j.status === 'failed')) refresh()
      } catch { /* transient; keep polling */ }
    }, 3000)
    return () => clearInterval(timer)
  }, [jobs])

  async function onUpload(e) {
    const file = e.target.files?.[0]
    if (!file) return
    setUploading(true)
    setError(null)
    try {
      const job = await api.upload(file)
      setJobs((prev) => [job, ...prev])
    } catch (err) {
      setError(err.message)
    } finally {
      setUploading(false)
      e.target.value = ''
    }
  }

  async function toggle(docId) {
    if (expanded === docId) { setExpanded(null); setDetail(null); return }
    setExpanded(docId)
    setDetail(null)
    try {
      setDetail(await api.document(docId))
    } catch (err) {
      setError(err.message)
    }
  }

  if (error && !docs) {
    return <p className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">{error}</p>
  }
  if (!docs) return <p className="text-sm text-slate-500">Loading corpus…</p>

  const totalPages = docs.reduce((s, d) => s + d.page_count, 0)
  const totalOcr = docs.reduce((s, d) => s + d.ocr_page_count, 0)

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-white p-4">
        <div className="flex gap-6 text-sm">
          <Stat label="documents" value={docs.length} />
          <Stat label="pages" value={totalPages.toLocaleString()} />
          <Stat
            label="OCR-routed"
            value={`${totalOcr} (${totalPages ? Math.round((totalOcr / totalPages) * 100) : 0}%)`}
          />
          <Stat label="fully scanned" value={docs.filter((d) => d.is_scanned).length} />
        </div>
        <label className="cursor-pointer rounded-md bg-slate-900 px-3 py-2 text-sm font-medium text-white hover:bg-slate-800">
          {uploading ? 'Uploading…' : 'Upload PDF'}
          <input type="file" accept="application/pdf" onChange={onUpload} className="hidden" />
        </label>
      </div>

      {jobs.length > 0 && (
        <div className="space-y-2">
          {jobs.map((j) => (
            <div key={j.job_id} className="rounded-lg border border-slate-200 bg-white px-4 py-2.5 text-sm">
              <div className="flex items-center justify-between">
                <span className="font-medium">{j.filename}</span>
                <span
                  className={`rounded px-2 py-0.5 text-xs ${
                    j.status === 'done' ? 'bg-emerald-50 text-emerald-700'
                      : j.status === 'failed' ? 'bg-red-50 text-red-700'
                      : 'bg-sky-50 text-sky-700'
                  }`}
                >
                  {j.stage} · {j.elapsed_s}s
                </span>
              </div>
              {j.error && <p className="mt-1 text-xs text-red-600">{j.error}</p>}
            </div>
          ))}
        </div>
      )}

      {error && <p className="rounded border border-red-200 bg-red-50 p-3 text-sm text-red-700">{error}</p>}

      <div className="overflow-hidden rounded-lg border border-slate-200 bg-white">
        <table className="w-full text-sm">
          <thead className="bg-slate-50 text-left text-xs uppercase tracking-wide text-slate-500">
            <tr>
              <th className="px-4 py-2.5 font-medium">Document</th>
              <th className="px-4 py-2.5 font-medium">Issuing body</th>
              <th className="px-4 py-2.5 font-medium">Year</th>
              <th className="px-4 py-2.5 text-right font-medium">Pages</th>
              <th className="px-4 py-2.5 text-right font-medium">OCR</th>
              <th className="px-4 py-2.5 font-medium">Source</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {docs.map((d) => (
              <>
                <tr
                  key={d.doc_id}
                  onClick={() => toggle(d.doc_id)}
                  className="cursor-pointer hover:bg-slate-50"
                >
                  <td className="px-4 py-2.5">
                    <p className="font-medium text-slate-800">{d.title || d.doc_id}</p>
                    <p className="font-mono text-xs text-slate-400">{d.doc_id}</p>
                  </td>
                  <td className="px-4 py-2.5 text-slate-600">{d.issuing_body}</td>
                  <td className="px-4 py-2.5 text-slate-600">{d.year}</td>
                  <td className="px-4 py-2.5 text-right text-slate-600">{d.page_count}</td>
                  <td className="px-4 py-2.5 text-right text-slate-600">
                    {d.ocr_page_count > 0
                      ? `${d.ocr_page_count} (${Math.round(d.ocr_fraction * 100)}%)`
                      : '—'}
                  </td>
                  <td className="px-4 py-2.5">
                    <span
                      className={`rounded px-2 py-0.5 text-xs font-medium ${
                        d.is_scanned
                          ? 'bg-amber-100 text-amber-800'
                          : d.ocr_page_count > 0
                            ? 'bg-sky-100 text-sky-800'
                            : 'bg-slate-100 text-slate-600'
                      }`}
                    >
                      {d.is_scanned ? 'scanned' : d.ocr_page_count > 0 ? 'mixed' : 'born digital'}
                    </span>
                  </td>
                </tr>
                {expanded === d.doc_id && (
                  <tr key={`${d.doc_id}-detail`}>
                    <td colSpan={6} className="bg-slate-50 px-4 py-3">
                      {!detail ? (
                        <p className="text-xs text-slate-500">Loading page routing…</p>
                      ) : (
                        <PageStrip pages={detail.pages} />
                      )}
                    </td>
                  </tr>
                )}
              </>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function Stat({ label, value }) {
  return (
    <div>
      <p className="text-xs uppercase tracking-wide text-slate-400">{label}</p>
      <p className="font-semibold text-slate-800">{value}</p>
    </div>
  )
}

/** One cell per page, coloured by route and OCR confidence. */
function PageStrip({ pages }) {
  return (
    <div>
      <p className="mb-2 text-xs text-slate-500">
        Per-page routing — hover for the router's reason. Amber cells were sent to OCR.
      </p>
      <div className="flex flex-wrap gap-1">
        {pages.map((p) => {
          const ocr = p.route === 'ocr'
          const weak = ocr && p.mean_conf < 65
          return (
            <span
              key={p.page_number}
              title={`page ${p.page_number} · ${p.route} · ${p.reason} · mean conf ${p.mean_conf}%`}
              className={`inline-block h-5 w-5 rounded text-center text-[9px] leading-5 ${
                weak ? 'bg-red-200 text-red-900'
                  : ocr ? 'bg-amber-200 text-amber-900'
                  : 'bg-slate-200 text-slate-600'
              }`}
            >
              {p.page_number}
            </span>
          )
        })}
      </div>
    </div>
  )
}
