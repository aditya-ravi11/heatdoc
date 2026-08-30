# HeatDoc

**OCR-aware retrieval-augmented generation over Indian heat-wave and disaster-management documents.**
Every answer carries a citation at the level of document, page, and bounding box — or the system refuses to answer.

<table>
<tr>
<td><b>Aditya Ravi</b><br/>16014223004<br/><a href="mailto:aditya.ravi@somaiya.edu">aditya.ravi@somaiya.edu</a></td>
<td><b>Atharva Indulkar</b><br/>16014223022<br/><a href="mailto:atharva.indulkar@somaiya.edu">atharva.indulkar@somaiya.edu</a></td>
</tr>
</table>

Department of Information Technology · Artificial Intelligence and Data Science
Generative AI — Internal Assessment I

📄 **[Read the paper](paper/heatdoc.pdf)** (IEEE format, 8 pages) · 📊 **[Full results outline](results/RESULTS_OUTLINE.md)**

---

## The problem

Public heat-wave guidance in India is published as PDFs that are often scans: skewed, stamped, multi-column, with figures whose axis labels defeat OCR entirely. Critically, the corpus is **mixed at the page level, not the document level** — only 2 of our 34 documents are wholly scanned, yet **33% of all 875 pages need OCR**, and 30 documents contain both kinds of page.

<p align="center">
<img src="results/figures/corpus_routing.png" width="88%" alt="Per-document page routing across the corpus"/>
</p>

A document-level "is this a scan?" flag mishandles the large majority of this corpus. So HeatDoc decides **per page** how to read it, keeps word-level OCR confidence and geometry throughout, and declines to answer when the evidence behind an answer is too weak or too damaged.

| | |
| --- | --- |
| Corpus | 34 documents, 875 pages, 288 (32.9%) routed to OCR |
| Index | 1,053 chunks — FAISS + BM25 + SQLite |
| OCR records | 50,003 words with confidence and bounding boxes |
| Gold set | 60 questions (47 answerable, 13 unanswerable) |
| Backends | Ollama `llama3.2:3b` (default), Groq (optional) |
| Runs on | Apple Silicon, CPU/MPS, **no CUDA**, no paid service |

---

## What it looks like

```bash
python scripts/ask.py "What is the heat wave criterion for coastal areas in India?"
```

```
ANSWER
  Coastal areas require a departure of 4.5 degrees or more from normal,
  or an actual maximum temperature of 37°C or more.

CITATIONS
  [1] ndma_national_framework_heatwave_2024 p3 [text_layer, conf 100%/100%]
      bbox(pdf_points): 38,88 -> 688,395
  [2] nidm_national_workshop_heatwave_2023 p11 [text_layer, conf 100%/100%]

VERIFICATION: passed -- 1/1 claims supported
```

Ask something outside the corpus and it declines rather than guessing:

```bash
python scripts/ask.py "Who won the 2019 cricket world cup?"
```

```
ABSTAINED (weak_retrieval)
  reason: best passage similarity 0.565 is below the 0.62 floor;
          the corpus does not appear to cover this question
```

---

## The application

FastAPI backend, React frontend, three views. The interface exists to make the generative contract **inspectable** — an answer is never shown without its claims, the evidence they cite, and the verdict of verification.

<p align="center">
<img src="docs/app_ask_answer.png" width="92%" alt="Ask view with an answered question, citation chips, and verification"/>
</p>

Citation chips `[1]` `[2]` resolve to specific pages; the verification panel reports **1/1 claims supported · passed**.

<p align="center">
<img src="docs/app_abstain.png" width="92%" alt="Abstention with reason"/>
</p>

An out-of-corpus question returns the abstention path, the measured quantity that triggered it, and the reason — a refusal with an audit trail.

<p align="center">
<img src="docs/app_evidence.png" width="92%" alt="Retrieved evidence expanded"/>
</p>

Every retrieved passage with its document, page, route (`text_layer` or `ocr`), and OCR confidence. A citation chip opens the source page with the cited region boxed — the end-to-end check that the coordinate chain is correct:

<p align="center">
<img src="docs/citation_box.png" width="62%" alt="Citation highlight drawn on the source page"/>
</p>

<details>
<summary><b>Corpus and Evaluation views</b></summary>

<p align="center">
<img src="docs/app_corpus.png" width="92%" alt="Corpus view showing per-document routing"/>
</p>

Per-document routing is visible directly: 288 of 875 pages took the OCR path, and the `mixed` badge on nearly every document is the case for routing per page.

<p align="center">
<img src="docs/app_evaluation.png" width="92%" alt="Evaluation dashboard"/>
</p>

The evaluation dashboard reads the same CSV artefacts this README cites, stamped with the run's commit, seed, and wall clock — and carries the self-graded-faithfulness caveat next to the number it qualifies.

</details>

---

## Headline results

### Reranking is the dominant lever

<p align="center">
<img src="results/figures/retrieval_curves.png" width="92%" alt="Retrieval recall@k and MRR across ablation arms"/>
</p>

| Arm | R@1 | R@5 | MRR | median ms |
| --- | --- | --- | --- | --- |
| Dense only | 0.489 | 0.809 | 0.632 | 44 |
| BM25 only | 0.468 | 0.787 | 0.617 | **32** |
| Hybrid, no rerank | 0.532 | 0.894 | 0.685 | 47 |
| **Hybrid + rerank** | **0.723** | **0.957** | **0.837** | 1,519 |

Cross-encoder reranking lifts MRR from 0.685 to 0.837 — more than fusion improves on its parts — at **32× the retrieval latency**.

### Grounding is essentially free

<p align="center">
<img src="results/figures/latency_breakdown.png" width="92%" alt="Per-stage latency breakdown"/>
</p>

| Stage | Median | p95 |
| --- | --- | --- |
| Retrieve (incl. rerank) | 1,589 ms | 1,642 ms |
| Generate | 28,604 ms | 34,321 ms |
| **Verify** | **0.9 ms** | **3.1 ms** |
| Total | 30,042 ms | 35,855 ms |

Verification — citation resolution, overlap checking, and numeric containment — costs **0.9 ms** against 28.6 s of generation. The entire safety apparatus is five orders of magnitude below the model call.

### The trained corrector: a negative result

<p align="center">
<img src="results/figures/answer_quality.png" width="92%" alt="Answer quality with bootstrap confidence intervals"/>
</p>

Our fine-tuned byT5 OCR corrector produces **no measurable downstream benefit**. On every metric the raw-text arm falls *inside* the corrected arm's 95% confidence interval:

| Metric | Corrected | Raw | Corrected 95% CI |
| --- | --- | --- | --- |
| Numeric match | 0.601 | 0.674 | [0.406, 0.776] |
| Fuzzy match | 0.468 | 0.489 | [0.340, 0.617] |
| Citation precision | 0.979 | 1.000 | [0.938, 1.000] |
| Faithfulness | 0.841 | 0.778 | [0.705, 0.955] |

We report this as it stands, and explain the mechanism: the two indexes genuinely differ (different top-5 pages on 25 of 60 questions), but **the cross-encoder absorbs the difference** — comparing two differently-corrected indexes, BM25 scores moved on 60/60 questions while reranked positions moved on **0/60**. Reranking is robust to upstream text perturbation, which bounds how much any text-level repair can matter.

### Confidence does not predict OCR-correction damage — length does

A second negative result, from a 36-point grid swept over stored correction pairs:

| Gate | Lines kept | Severe shrink | Emptied |
| --- | --- | --- | --- |
| Confidence only (<90) | 100% | 5.5% | 96 |
| `conf ≥ 60` | 37% | 3.3% | 35 |
| `len ≥ 10` | **77%** | **1.0%** | **0** |
| `len ≥ 15` (adopted) | 68% | **0.5%** | **0** |

A confidence floor of 60 discards 63% of the population to halve damage; a length floor of 10 discards 23% to cut it 5.5× and eliminate every emptied line. The bottom confidence tier of this corpus is not damaged English — it is chart axes, rotated captions, and Odia/Gujarati/Hindi pages OCR'd with `lang: eng`, which are unrepairable.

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

**One coordinate space.** OCR boxes come from a 300 DPI raster, PyMuPDF boxes come in PDF points, and deskew rotates the raster again. All three are normalised back to PDF points via a per-page affine transform. Without this, citation highlights land in the wrong place *while looking correct* — the failure mode no amount of downstream testing catches.

**Chunks never span pages.** A chunk maps to exactly one page image and one bounding box, so a citation chip can always be rendered. That costs a little context at page boundaries and is worth it.

**Abstention is gated on corpus similarity, not retrieval score.** The retrieval score means something different in every mode — on one query the same top-ranked chunk scored 0.032, 0.828, 8.316, and 30.772 under four retrievers. A fixed floor on that would make refusal an artifact of configuration. The gate uses a corpus-wide cosine similarity, identical across all arms.

---

## Setup

**Python 3.11 required.** Several pinned dependencies break on 3.13.

```bash
brew install tesseract          # required; fails loudly if missing
ollama serve && ollama pull llama3.2:3b

python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # only needed for the optional Groq backend
```

### Build the corpus and index

```bash
python scripts/fetch_corpus.py       # download PDFs into data/raw/
python scripts/ingest_all.py         # route, OCR, persist (resumable)
python scripts/build_manifest.py     # data/manifest.csv
python scripts/build_index.py        # FAISS + BM25 + SQLite
```

Ingestion is content-hash cached and resumable; a full cold ingest takes 30–60 minutes, dominated by Tesseract.

### Web app

```bash
uvicorn app.main:app --reload        # terminal 1
cd frontend && npm install && npm run dev   # terminal 2
```

Open http://localhost:5173 — three views: **Ask** (citation chips open the source page with the region boxed), **Corpus** (per-document routing), **Evaluation** (results dashboard).

---

## Evaluation

```bash
python -m eval.run_all               # everything: 11 arms, ~2.8 h
python -m eval.run_all --quick       # retrieval arms only, no LLM calls
```

Writes `results/metrics.csv`, `results/ablations.csv`, `results/run_card.json`, and figures into `results/figures/`.

Ablations run **one factor at a time** from a fixed baseline. Ablations 1, 3, and 4 make no LLM call at all. Ablation 1 runs separately because each arm must re-OCR pages:

```bash
python scripts/ablate_preprocessing.py --pages 16
python scripts/calibrate_routing.py            # how the routing threshold was chosen
python scripts/calibrate_correction_gate.py    # how the correction gate was chosen
```

Seeds are fixed, temperature is 0, and every results row records the git commit, config hash, seed, answering-model digest, and judge identity.

### What is deliberately not measured

Three things report `NOT_AVAILABLE` rather than a number:

- **CER/WER** until `eval/ocr_gold/` holds verified page transcriptions. 19 pages are selected and rendered, with model-produced first-pass drafts in `eval/ocr_gold/drafts/` awaiting line-by-line verification. A corrector scored against the noise generator that trained it measures only whether it can invert one Python function, so the synthetic set is tagged `synthetic_holdout` and kept out of headline numbers.
- **Ablation 6** (hosted backend) without `GROQ_API_KEY`.
- **An independent faithfulness judge** — currently `judge_self_graded=true`, and every row says so.

No unavailable measurement is imputed anywhere.

---

## Testing

```bash
pytest tests/ -v     # 263 tests
```

Covers page routing, the coordinate round-trip through deskew, chunk metadata integrity, citation resolution, verification (including a fluent paraphrase that changes 37 to 45), the OCR-correction degeneracy guard, and the noise generator's calibration.

---

## Layout

```
heatdoc/
  app/          FastAPI backend
  frontend/     Vite + React + Tailwind
  core/         the pipeline, one module per stage
  train/        noise generator, local trainer, Colab notebook
  eval/         gold set, metrics, ablation runner, figures
  configs/      default.yaml plus one overlay per ablation
  data/         raw, processed, manifest, index
  results/      metrics, ablations, figures, RESULTS_OUTLINE.md
  paper/        LaTeX source and the built PDF
  scripts/      CLI entry points
  tests/
```

All tunables live in `configs/default.yaml`. Ablation overlays state only their diff and are deep-merged on top of it. Secrets live in `.env`.

---

## Notes for reproduction

`core/__init__.py` pins `OMP_NUM_THREADS=1` before any submodule imports torch or faiss. This is not tuning — both libraries ship their own OpenMP runtime, and on this machine the first sentence-transformers encode aborts the process at 2 or 4 threads and succeeds only at 1. The failure is import-order dependent and therefore intermittent, which makes it exactly the fault that kills a long evaluation sweep halfway through.

The trained model weights (`models/ocr_corrector/`, 1.1 GB) are not committed. Reproduce with `python train/train_local.py` (~173 min on CPU); the resulting losses were 0.253 training, 0.093 validation. The full training record — hyperparameters, per-epoch history, seed, and git commit — is preserved at [`results/training_card.json`](results/training_card.json).
