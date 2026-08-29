/**
 * Thin API client.
 *
 * Every call surfaces the backend's own error detail rather than a generic
 * message. When the local LLM is down or the index has not been built, the
 * backend returns a message that names the fix, and hiding that behind
 * "something went wrong" would waste the user's time.
 */

const BASE = '/api'

async function request(path, options = {}) {
  const response = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  })
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`
    try {
      const body = await response.json()
      if (body.detail) detail = body.detail
    } catch {
      // Response was not JSON; keep the status line.
    }
    throw new Error(detail)
  }
  return response.json()
}

export const api = {
  health: () => request('/health'),
  documents: () => request('/documents'),
  document: (docId) => request(`/documents/${encodeURIComponent(docId)}`),
  jobs: () => request('/jobs'),
  job: (jobId) => request(`/jobs/${jobId}`),
  metrics: () => request('/metrics'),

  ask: (question, opts = {}) =>
    request('/ask', { method: 'POST', body: JSON.stringify({ question, ...opts }) }),

  advisory: (district, forecastTempC) =>
    request('/advisory', {
      method: 'POST',
      body: JSON.stringify({ district, forecast_temp_c: forecastTempC }),
    }),

  upload: async (file) => {
    const form = new FormData()
    form.append('file', file)
    const response = await fetch(`${BASE}/documents/upload`, { method: 'POST', body: form })
    if (!response.ok) {
      let detail = `${response.status} ${response.statusText}`
      try {
        const body = await response.json()
        if (body.detail) detail = body.detail
      } catch { /* keep status line */ }
      throw new Error(detail)
    }
    return response.json()
  },

  /**
   * URL for a page render with a citation region boxed.
   * Boxes are passed in PDF points; the backend maps them to render pixels.
   */
  pageImageUrl: (docId, pageNumber, bbox) => {
    const params = new URLSearchParams()
    if (bbox) params.set('boxes', JSON.stringify([bbox]))
    const query = params.toString()
    return `${BASE}/page/${encodeURIComponent(docId)}/${pageNumber}${query ? `?${query}` : ''}`
  },

  figureUrl: (name) => `${BASE}/figures/${name}`,
}
