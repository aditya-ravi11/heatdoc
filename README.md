# HeatDoc

OCR-aware retrieval-augmented generation over Indian government heatwave and
disaster management documents. Every answer carries citations at the level of
document, page, and bounding box — or the system refuses to answer.

Built for a Generative AI course assignment with two deliverables: a running
application and a research paper. That second deliverable is why the repository
is arranged the way it is — every configuration is switchable, every run stamps
its git commit and config hash, and no metric is ever imputed.

---

## What it does

Most of the corpus is scanned: skewed pages, stamps, multi-column tables, and
figures whose axis labels defeat OCR entirely. A text-layer extractor returns
nothing useful for 33% of the pages here. So the pipeline decides per page how
to read it, keeps word-level OCR confidence and geometry throughout, and refuses
to answer when the evidence behind an answer is too weak or too damaged.

| | |
| --- | --- |
| Corpus | 34 documents, 875 pages, 288 (33%) routed to OCR |
| Index | 1,053 chunks, FAISS + BM25 + SQLite |
| OCR records | 206,398 words with confidence and bounding boxes |
| Backends | Ollama `llama3.2:3b` (default), Groq (optional) |
| Runs on | Apple Silicon, CPU/MPS, no CUDA |

---

## Setup

### 1. System dependencies

```bash
brew install tesseract
```

Tesseract is required. If it is missing the pipeline fails immediately with the
install command rather than producing empty pages.

Ollama, for the default LLM backend:

```bash
ollama serve
ollama pull llama3.2:3b
```

### 2. Python

**Python 3.11 is required.** Several pinned dependencies break on 3.13.

```bash
cd heatdoc
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configuration

```bash
cp .env.example .env
```

`.env` is only needed for the optional Groq backend. Everything runs end to end
with no API key and no paid service.

---

## Running it

### Build the corpus and index

```bash
python scripts/fetch_corpus.py       # download PDFs into data/raw/
python scripts/ingest_all.py         # route, OCR, persist (resumable)
python scripts/build_manifest.py     # data/manifest.csv
python scripts/build_index.py        # FAISS + BM25 + SQLite
```

Ingestion is resumable and content-hash cached, so re-running only processes
what changed. A full cold ingest of this corpus takes roughly 30–60 minutes,
dominated by Tesseract.

### Ask something

```bash
python scripts/ask.py "What is the heat wave criterion for coastal areas in India?"
```

```
ANSWER
  Coastal areas require a departure of 4.5 degrees or more from normal,
  provided the actual max temperature is 37°C or more.

CITATIONS
  [1] ndma_national_framework_heatwave_2024 p3 [text_layer, conf 100%/100%]
      bbox(pdf_points): 38,88 -> 688,395

VERIFICATION: passed -- 1/1 claims supported
```

Ask something outside the corpus and it declines:

```bash
python scripts/ask.py "Who won the 2019 cricket world cup?"
```

```
ABSTAINED (weak_retrieval)
  reason: best passage similarity 0.565 is below the 0.62 floor;
          the corpus does not appear to cover this question
```

### Draft an advisory

```bash
python scripts/ask.py --advisory --district Ahmedabad --temp 44
```

### Inspect retrieval without the LLM

```bash
python scripts/query.py "yellow alert threshold" --mode bm25 --k 5
python scripts/query.py "cool roofs" --no-rerank --show-text
```

### Run the evaluation

```bash
python -m eval.run_all            # everything
python -m eval.run_all --quick    # retrieval arms only, no LLM calls
```

Writes `results/metrics.csv`, `results/ablations.csv`, `results/ocr_metrics.json`,
`results/run_card.json`, and figures into `results/figures/`.

Note that `--quick` rewrites both CSVs from only the arms it ran, so it drops the
generation rows. Use it to iterate on retrieval, not to refresh a full results set.

**Ablation 1 runs separately.** Preprocessing changes OCR output rather than
retrieval ranking, and each arm has to re-OCR pages, so it cannot share the
harness above:

```bash
python scripts/ablate_preprocessing.py --pages 16
```

Writes `results/preprocessing_ablation.csv`. Reports CER against
`eval/ocr_gold/` where transcriptions exist, and mean confidence beside word
yield otherwise — never confidence alone, because a configuration can raise it
by erasing faint characters rather than reading them.

**Routing calibration** (how the text-layer threshold was chosen):

```bash
python scripts/calibrate_routing.py    # writes results/routing_calibration.csv
```

### Web app

```bash
# terminal 1
uvicorn app.main:app --reload

# terminal 2
cd frontend && npm install && npm run dev
```

Open http://localhost:5173. Three views: **Ask** (answers with citation chips
that open the source page with the cited region boxed), **Corpus** (per-document
and per-page routing), **Evaluation** (the results dashboard).

---

## Pipeline

| Stage | Module | What it does |
| --- | --- | --- |
| 1 | `core/ingest.py` | Per-page routing on character density **and** a gibberish ratio |
| 2 | `core/preprocess.py` | Grayscale, deskew, denoise, threshold, border cleanup — each toggleable |
| 3 | `core/ocr.py` | `image_to_data`: per-word text, confidence, bbox, block/line ids |
| 4 | `core/correct.py` | Fine-tuned byt5-small OCR correction, applied selectively |
| 5 | `core/chunk.py` | Layout-aware chunking that respects blocks and headings |
| 6 | `core/index.py` | FAISS + BM25 + SQLite over one chunk order |
| 7 | `core/retrieve.py` | BM25 ∥ dense → RRF → cross-encoder → OCR confidence gate |
| 8 | `core/generate.py` | Numbered evidence, strict JSON schema, one informed retry |
| 9 | `core/verify.py` | Citation resolution, support checking, numeric containment |
| 10 | `core/advisory.py` | District + forecast temperature → grounded public advisory |

### Three decisions worth knowing about

**One coordinate space.** OCR boxes come from a 300 DPI raster, PyMuPDF boxes
come in PDF points, and deskew rotates the raster again. All three are
normalised back to PDF points with the per-page affine transform stored
alongside. Without this, citation highlights land in the wrong place *while
looking correct* — the failure mode that no amount of downstream testing
catches. `scripts/inspect_page.py` renders a page with its stored boxes drawn on
top, which is the check that this actually holds.

**Chunks never span pages.** A chunk maps to exactly one page image and one
bounding box, so a citation chip can always be rendered. That costs a little
context at page boundaries and is worth it.

**Abstention is gated on corpus similarity, not retrieval score.** The retrieval
score means something different in every mode — on one query the same top-ranked
chunk scored 8.13 reranked, 0.031 as RRF, 18.03 under BM25, and 0.80 under dense
retrieval. A fixed floor on that would make the abstention decision an artifact
of which retriever was switched on. The gate uses a corpus-wide cosine
similarity instead, which is identical across all arms.

---

## Trained component

`google/byt5-small`, fine-tuned for OCR error correction. Byte-level, because a
subword tokenizer shatters `Tamporature` into fragments sharing almost nothing
with `Temperature`, while at byte level the two are a few edits apart.

Training data is synthetic, built from clean born-digital text corrupted by
`train/noise_generator.py`. Every substitution class in that generator was read
off real low-confidence lines in this corpus:

| Observed OCR | Truth |
| --- | --- |
| `Maxamum Tamporature` | Maximum Temperature |
| `Whan minum lemparntuce` | When minimum temperature |
| `Departum from nornot` | Departure from normal |
| `Sevore Cycianic Storm` | Severe Cyclonic Storm |
| `Wind spood` / `apeod` | Wind speed |
| `fanoraccess` | fans or access |
| `4.5 "S to -6.4 4G` | 4.5 °C to -6.4 °C |

Noise rates are sampled from the confidence distribution measured over the
corpus's 50,003 real OCR words, which is strongly bimodal (p25 = 49, p50 = 93).
Training at a uniform rate would model a world that does not exist here.

```bash
python scripts/export_training_data.py   # writes train/data/
# upload train/data/ to train/ocr_correction_colab.ipynb, run, download
unzip ~/Downloads/ocr_corrector.zip -d models/
```

The corrector's downstream effect is measured and **negative-to-neutral**: on
the 60-question set the raw-text arm's value falls inside the corrected arm's
95% confidence interval on every metric, so no difference is distinguishable
from zero. That result is reported as it stands — see `results/RESULTS_OUTLINE.md` §4.

Two of its failure modes are contained rather than ignored. Lines shorter than
`correct.min_chars` are never sent, because the corpus grid in
`results/correction_gate_calibration.csv` shows **length, not confidence**,
predicts whether the model damages a line. And a correction that degenerated
into a repetition loop — greedy byte-level decoding emitting one token to the
length ceiling, turning `|___ 35] KERALA AND MAHE` into 192 underscores — is
discarded in favour of the raw line.

---

## Evaluation

`eval/gold.jsonl` holds the question set: factual lookup, numeric threshold,
table lookup, and unanswerable. Every expected answer was verified against the
source text, not written from memory.

Metrics: recall@{1,5,10} and MRR against expected source pages; numeric and
fuzzy answer match; citation precision; true/false abstention rates; CER/WER on
hand-transcribed pages; per-stage median and p95 latency.

Ablations run **one factor at a time** from a fixed baseline. The full
factorial would be hundreds of configurations at ~25 s per generation, which is
days of compute for claims the paper does not make. Retrieval-only arms
(Ablations 1, 3, 4) run with **no LLM call at all**.

### What is deliberately not measured

Three things report `NOT_AVAILABLE` rather than a number:

- **CER/WER** until `eval/ocr_gold/` contains hand-transcribed pages. The
  synthetic held-out set is development signal only — a corrector scored against
  the noise generator that trained it measures whether it can invert one Python
  function. This is the only measurement that can establish whether the
  corrector is *accurate*; Ablation 2 below establishes only that it does not
  change downstream answers.
- **Ablation 6** (Groq) without `GROQ_API_KEY`, and with it the independent
  faithfulness judge — `judge_self_graded` is currently `true`.

To produce the OCR ground truth:

```bash
python scripts/pick_ocr_gold.py --render
```

This selects 20 pages stratified across confidence bands — not worst-first,
which would measure only uncorrectable chart axes, and not at random, which
would draw mostly from the clean mode — and renders them for transcription. See
`eval/ocr_gold/README.md`.

---

## Testing

```bash
pytest tests/ -v
```

Covers page routing, the coordinate round-trip through deskew, chunk metadata
integrity, citation resolution, verification (including a fluent paraphrase that
changes 37 to 45), and the noise generator's calibration.

---

## Layout

```
heatdoc/
  app/          FastAPI backend
  frontend/     Vite + React + Tailwind
  core/         the pipeline, one module per stage
  train/        noise generator and Colab notebook
  eval/         gold set, metrics, ablation runner, figures
  configs/      default.yaml plus one overlay per ablation
  data/         raw, processed, manifest, index
  results/      metrics, ablations, figures
  scripts/      CLI entry points
  tests/
```

All tunables live in `configs/default.yaml`. Ablation overlays state only their
diff and are deep-merged on top of it. Secrets live in `.env`.

---

## Notes for reproduction

`core/__init__.py` pins `OMP_NUM_THREADS=1` before any submodule imports torch
or faiss. This is not tuning — both libraries ship their own OpenMP runtime, and
on this machine the first sentence-transformers encode aborts the process at 2 or
4 threads and succeeds only at 1. The failure is import-order dependent and
therefore intermittent, which makes it exactly the fault that kills a long
evaluation sweep halfway through.

Seeds are fixed, LLM temperature is 0, and every results file records the git
commit, config hash, seed, the answering model's digest, and the judge model's
identity.
