# HeatDoc

Question answering over Indian government heatwave and disaster-management
documents. Most of the corpus is scanned PDFs — skewed, stamped, low-contrast,
multi-column — so the system routes each page between the embedded text layer
and OCR, keeps word-level confidence and geometry throughout, and grounds every
generated claim in a document, page, and bounding box. When the evidence is weak
or the supporting OCR spans are low-confidence, it abstains rather than guessing.

> **Status: Phase 1 complete** (ingestion, routing, OCR with confidence capture,
> processed JSON store). Phases 2–7 — chunking/retrieval, generation with
> verification, the trained OCR corrector, the evaluation harness, and the
> API/frontend — are not built yet. See *Build phases* below.

## Requirements

- macOS on Apple Silicon (CPU/MPS; no CUDA anywhere in the pipeline)
- **Python 3.11** — not 3.12 or 3.13, several dependencies break
- **Tesseract 5.x** with English data
- **Ollama** running locally with `llama3.2:3b` pulled (needed from Phase 3 on)
- Node 20+ (frontend only, Phase 6)

## Setup

```bash
brew install tesseract
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env      # optional: add GROQ_API_KEY for the second backend
```

If Tesseract is missing, the pipeline fails immediately with installation
instructions rather than silently skipping scanned pages.

## Getting the corpus

```bash
python scripts/fetch_corpus.py --dry-run    # list what will be fetched
python scripts/fetch_corpus.py              # download into data/raw/
```

Source URLs live in `configs/corpus_sources.yaml`, not in code. Each download is
verified to be a real PDF — several government portals answer a dead link with an
HTML error page and HTTP 200 — and provenance is recorded in
`data/raw/sources.json`.

**Government portals rot.** Some entries will fail; the fetcher reports them and
carries on. To add documents, append entries to `configs/corpus_sources.yaml` and
re-run. The IMD press-release archive is the most reliable source and follows a
stable pattern:

```
https://internal.imd.gov.in/press_release/YYYYMMDD_pr_NNNN.pdf
```

listed at <https://internal.imd.gov.in/pages/press_release_mausam.php>.

To use your own PDFs instead, drop them into `data/raw/` — the filename stem
becomes the document id — and skip the fetch step.

## Running the pipeline

```bash
python scripts/calibrate_routing.py     # measure the routing signals (fast, no OCR)
python scripts/ingest_all.py            # route, preprocess, OCR, persist
python scripts/build_manifest.py        # write data/manifest.csv
```

Ingestion is resumable: a document whose source bytes and ingest-relevant config
are both unchanged is skipped. Pass `--force` to re-ingest.

Inspect the result of any page, with the stored boxes drawn on a fresh render:

```bash
python scripts/inspect_page.py --doc <doc_id> --page 4 --level word
```

## How a page is routed

Each page is decided independently, because a single Heat Action Plan routinely
carries born-digital body text with scanned annexures bolted on the end. Two
signals drive it:

- **Character density** — alphanumeric characters from the text layer per square
  inch of page. A near-empty text layer means the page is an image.
- **Gibberish ratio** — the share of tokens failing a word-shape heuristic. This
  catches *poisoned* text layers: PDFs already carrying a text layer from
  somebody else's poor OCR pass. Density alone would accept those and inherit
  their errors.

`scripts/calibrate_routing.py` reports the measured distribution, so the
threshold is defended by data rather than assumed.

## Coordinate spaces

Three spaces appear in this pipeline, and confusing them produces citations that
look plausible while pointing at the wrong text — the worst failure mode
available, because it is invisible in the UI.

| Space | Meaning |
|---|---|
| `PDF_POINTS` | PyMuPDF page space, 72/inch, top-left origin. **Canonical.** |
| `RASTER_PX` | Pixels of the page rendered at `ingest.raster_dpi` |
| `DESKEWED_PX` | Pixels after deskew rotated the raster — what Tesseract reports |

Every box persisted to `data/processed/` is in `PDF_POINTS`. `PageTransform`
carries the affine needed to get there, and `BBox` refuses to union boxes across
spaces. Only deskew is permitted to change geometry: border cleanup *paints* the
margin white rather than cropping, so the mapping stays a single affine.

## Configuration

All tunables live in `configs/default.yaml`; module bodies do not hardcode values
that appear there. Ablation configs state only their diff and are deep-merged on
top. Secrets go in `.env` (gitignored); `.env.example` is committed.

Every results file carries a config hash and the git commit that produced it,
with `-dirty` appended when the working tree has uncommitted changes.

## Tests

```bash
.venv/bin/python -m pytest tests/ -v
```

Covers page routing (including the poisoned-text-layer case), the coordinate
round-trip through deskew, deskew robustness against scan borders, and
preprocessing toggles.

## Build phases

| Phase | Scope | Status |
|---|---|---|
| 1 | Ingestion, routing, OCR with confidence, processed store | done |
| 2 | Chunking, FAISS + BM25 indexing, hybrid retrieval, CLI query | not started |
| 3 | Generation with strict schema, verification, abstention | not started |
| 4 | Noise generator, byt5-small corrector (Colab), integration | not started |
| 5 | Evaluation harness and ablation runner | not started |
| 6 | FastAPI backend and React frontend | not started |
| 7 | Figures, results tables, README completion | not started |

## Repository layout

```
app/       FastAPI backend (Phase 6)
core/      pipeline modules, one per stage
configs/   default.yaml, corpus_sources.yaml, ablation overlays
data/      raw PDFs, processed JSON, manifest, caches
eval/      gold set, runners, judge prompts (Phase 5)
frontend/  Vite + React (Phase 6)
models/    exported weights (Phase 4)
results/   metrics, ablations, figures
scripts/   CLI entry points
tests/     pytest suite
train/     noise generator and Colab notebook (Phase 4)
```
