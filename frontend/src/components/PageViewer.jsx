/**
 * Modal that shows the source page with the cited region boxed.
 *
 * This closes the loop the whole system is built around: the answer says
 * something, the chip says which chunk, and this shows the pixels. Because
 * bounding boxes are stored in PDF points, the same box renders correctly at
 * any DPI the backend chooses.
 */

import { useEffect, useState } from 'react'
import { api } from '../api'

export default function PageViewer({ citation, onClose }) {
  const [loaded, setLoaded] = useState(false)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    function onKey(e) {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const src = api.pageImageUrl(citation.doc_id, citation.page_number, citation.bbox)

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/60 p-4"
      onClick={onClose}
    >
      <div
        className="flex max-h-[92vh] w-full max-w-4xl flex-col overflow-hidden rounded-lg bg-white"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between border-b border-slate-200 px-5 py-3">
          <div className="min-w-0">
            <p className="truncate text-sm font-medium">
              {citation.doc_id} — page {citation.page_number}
            </p>
            <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-500">
              <span
                className={`rounded px-1.5 py-0.5 ${
                  citation.route === 'ocr'
                    ? 'bg-amber-100 text-amber-800'
                    : 'bg-slate-100 text-slate-600'
                }`}
              >
                {citation.route === 'ocr' ? 'read by OCR' : 'text layer'}
              </span>
              {citation.route === 'ocr' && (
                <span>
                  confidence {Math.round(citation.mean_conf)}% mean,{' '}
                  {Math.round(citation.min_conf)}% worst word
                </span>
              )}
              {citation.heading && <span>· {citation.heading}</span>}
            </div>
          </div>
          <button
            onClick={onClose}
            className="ml-4 shrink-0 rounded px-2 py-1 text-sm text-slate-400 hover:bg-slate-100"
          >
            Close
          </button>
        </div>

        <div className="flex-1 overflow-auto bg-slate-100 p-4">
          {!loaded && !failed && (
            <p className="py-16 text-center text-sm text-slate-500">Rendering page…</p>
          )}
          {failed ? (
            <p className="py-16 text-center text-sm text-red-600">
              Could not render this page. The source PDF may be missing from data/raw/.
            </p>
          ) : (
            <img
              src={src}
              alt={`${citation.doc_id} page ${citation.page_number} with the cited region highlighted`}
              onLoad={() => setLoaded(true)}
              onError={() => setFailed(true)}
              className={`mx-auto max-w-full shadow-sm ${loaded ? '' : 'hidden'}`}
            />
          )}
        </div>

        <div className="border-t border-slate-200 px-5 py-3">
          <p className="text-xs font-medium uppercase tracking-wide text-slate-400">
            Cited text
          </p>
          <p className="mt-1 max-h-24 overflow-auto text-sm text-slate-600">
            {citation.snippet}
          </p>
          <p className="mt-2 font-mono text-[11px] text-slate-400">
            bbox ({citation.bbox.space}) {citation.bbox.x0.toFixed(0)},{citation.bbox.y0.toFixed(0)}
            {' → '}
            {citation.bbox.x1.toFixed(0)},{citation.bbox.y1.toFixed(0)}
          </p>
        </div>
      </div>
    </div>
  )
}
