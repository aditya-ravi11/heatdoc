# Results outline

What each measurement shows, and what it supports. Numbers come from
`results/ablations.csv`, `results/metrics.csv`, `results/ocr_metrics.json`,
`results/preprocessing_ablation.csv`, `results/correction_report.json` and
`results/correction_gate_calibration.csv`. Every file records the git commit,
config hash and seed of the run that produced it.

**This is an outline of findings, not paper prose.**

---

## 0. Reading these numbers

Gold set: **60 questions — 47 answerable, 13 unanswerable** (numeric 15, table
12, factual 20, unanswerable 13). Every proportion in `ablations.csv` carries a
bootstrap 95% CI. Where a difference between arms falls inside those intervals,
this outline says so rather than ranking the arms.

Ablations run **one factor at a time** from a fixed baseline and are presented
in numerical order: 1 preprocessing, 2 OCR correction, 3 retrieval, 4 confidence
gate, 5 verification, 6 language-model backend. Retrieval-only arms (1, 3, 4)
make no LLM call.

Three arms share config hash `40210671ace6` — `retrieval_hybrid_rerank`,
`confidence_gate_on`, `baseline`. All three are the default configuration
measured in three different roles.

Faithfulness is judged by `llama3.2:3b`, the model that produced the answers.
Every row records `judge_model` and `judge_self_graded`. Treat that column as
indicative; the judge-free metrics — retrieval recall, citation precision,
abstention rates, latency — carry the analysis.

---

## 1. Corpus and per-page routing

**Shows:** routing per *page* rather than per document is necessary, not a refinement.

| Measure | Value |
| --- | --- |
| Documents | 34 |
| Pages | 875 |
| Pages routed to OCR | 288 (32.9%) |
| Documents *fully* scanned | 2 |
| Indexed chunks | 1,053 |
| OCR words with confidence + geometry | 206,398 |

Only 2 of 34 documents are wholly scanned, yet 33% of pages need OCR. A
document-level flag would mis-handle the mixed majority.

Figure: `figures/corpus_routing.png`. Calibration: `routing_calibration.csv`.

---

## 2. Ablation 1 — image preprocessing (16 OCR pages × 8 arms)

| Arm | mean conf | words/page |
| --- | --- | --- |
| full preprocessing | 73.28 | 368.8 |
| no preprocessing | 81.58 | 216.8 |
| no deskew | 73.03 | 369.7 |
| deskew only | 81.79 | 216.5 |
| no denoise | 72.04 | 374.1 |
| no threshold | 81.74 | 224.1 |
| deskew (Hough) | 73.03 | 369.7 |
| deskew (minAreaRect) | 72.68 | 371.9 |

**Shows: binarisation is the whole of the preprocessing effect.** Arms with
thresholding read **152 more words per page (+70%, 217 → 369)** at 8.5 fewer
confidence points. Every arm without thresholding collapses to ~217 words and
~81.6 confidence.

The usual caution — that a configuration can raise confidence by erasing faint
characters — applies here to the *no-threshold* arms, since they are the
higher-confidence ones and they read less. Whether the extra 152 words/page are
recovered text or noise requires CER (§10).

**Deskew has no measurable effect on this corpus**, for a reason worth stating:
the pages are barely skewed. Measured over the 16 sampled pages —

| estimator | pages with \|angle\| > 0.01° | mean \|angle\| | max \|angle\| |
| --- | --- | --- | --- |
| projection profile (default) | 16/16 | 0.053° | 0.100° |
| Hough | 0/16 | 0.000° | 0.000° |
| minAreaRect | 8/16 | 0.341° | 1.255° |

Hough reports exactly 0.000° everywhere because `minLineLength = width/6 =
413 px` admits only table rules and page borders, which are axis-aligned:
53/61, 760/762 and 207/207 near-horizontal segments measured exactly zero on
three inspected pages. Text baselines carry the skew signal and are too short to
qualify. Hough is therefore not merely weaker on this corpus — it is
inapplicable, and measurably so.

---

## 3. Ablation 2 — OCR correction (corrected vs raw text)

| Metric | corrected | raw | Δ | corrected 95% CI | raw inside CI? |
| --- | --- | --- | --- | --- | --- |
| recall@1 | 0.723 | 0.723 | +0.000 | — | — |
| MRR | 0.837 | 0.833 | +0.004 | — | — |
| numeric match | 0.601 | 0.674 | −0.072 | [0.406, 0.776] n=23 | yes |
| fuzzy match | 0.468 | 0.489 | −0.021 | [0.340, 0.617] n=47 | yes |
| content recall | 0.553 | 0.577 | −0.024 | [0.448, 0.652] n=47 | yes |
| citation precision | 0.979 | 1.000 | −0.021 | [0.938, 1.000] n=48 | yes |
| faithfulness | 0.841 | 0.778 | +0.063 | [0.705, 0.955] n=44 | yes |
| false abstention | 0.064 | 0.043 | +0.021 | — | — |
| true abstention | 0.769 | 0.923 | −0.154 | — | — |

**Shows:** the trained corrector produces **no measurable downstream benefit** on
this corpus. The raw-text value falls inside the corrected arm's 95% CI on every
metric, so no difference is distinguishable from zero at n=60.

- Supported: "correction did not improve end-to-end answer quality here."
- Not supported: "correction makes answers worse" — no delta clears its CI.
- Not supported: any claim about correction *accuracy*, which needs CER (§10).

**Why the effect is small despite large text changes.** The corrected and raw
indexes return different top-5 pages on 25/60 questions and different top-5
evidence text on 37/60 — the two corpora genuinely differ. The cross-encoder
absorbs it: across two differently-corrected indexes, BM25 top-scores moved on
60/60 questions while the reranked arm changed rank on 0/60. **Reranking is
robust to upstream text perturbation**, which is a result in its own right and
bounds how much any text-level repair can matter downstream.

---

## 4. Ablation 3 — retrieval (no LLM in any arm)

| Arm | R@1 | R@5 | R@10 | MRR | median ms |
| --- | --- | --- | --- | --- | --- |
| dense only | 0.489 | 0.809 | 0.851 | 0.632 | 44 |
| BM25 only | 0.468 | 0.787 | 0.894 | 0.617 | **33** |
| hybrid, no rerank | 0.532 | 0.894 | 0.915 | 0.685 | 48 |
| **hybrid + rerank** | **0.723** | **0.957** | **0.957** | **0.837** | 1,519 |

**Shows:** cross-encoder reranking is the single largest lever in the pipeline —
MRR 0.685 → 0.837, R@1 0.532 → 0.723 — at **32× retrieval latency** (48 ms →
1,519 ms). Fusion beats either retriever alone; reranking beats fusion by more
than fusion beats its parts.

Figure: `figures/retrieval_curves.png`.

---

## 5. Ablation 4 — OCR confidence gate

Recall@1, recall@5 and MRR are identical with the gate on and off (0.723 /
0.957 / 0.837). What the gate does is visible elsewhere:

| | gate on | gate off |
| --- | --- | --- |
| OCR chunks in top-10 (summed over 60 questions) | **97** | 118 |
| lowest top-chunk mean confidence | **89.6** | 65.0 |
| items with a different `first_hit_rank` | 0 / 60 | — |

**Shows:** the gate down-weights low-confidence passages — 21 fewer OCR chunks
in the top-10, and the worst top-ranked chunk's confidence rises from 65.0 to
89.6 — but never changed *which* page ranked first, so recall and MRR cannot
move. State it as measured: the gate changes what is surfaced, not what ranks
first, at n=60.

---

## 6. Ablation 5 — verification and abstention

| Arm | numeric | fuzzy | content recall | citation precision | false abst. | true abst. |
| --- | --- | --- | --- | --- | --- | --- |
| baseline (verify on, strip) | 0.601 | 0.468 | 0.553 | 0.979 | 0.064 | 0.769 |
| no verification | 0.630 | 0.489 | 0.574 | not computed | 0.043 | 0.769 |
| strict (abstain not strip) | 0.601 | 0.468 | 0.553 | 0.979 | 0.064 | 0.769 |

**Shows a trade-off:** verification costs answer quality (numeric 0.630 → 0.601)
and one additional false abstention (3 vs 2 of 47), in exchange for enforcing the
citation contract. Both deltas are inside their CIs.

**Strip and abstain coincide on this data, provably.** The two policies can only
diverge on an answer holding *both* a supported and an unsupported claim, which
occurred **0/60 times**: `llama3.2:3b` emitted a single claim on 41 of 46
answers, and stripping the only claim leaves 0 supported claims — below
`min_supported_claims: 1` — which abstains anyway. Report the mechanism; the
policies would separate only on multi-claim answers.

**Citation contract holds:** 46 answered items, **0** with zero citations.

Figures: `figures/abstention_rates.png`, `figures/answer_quality.png`.

---

## 7. Citation page precision needs its denominator

Raw value **0.501**. Read alone it suggests half the citations are wrong. It does not.

| n_citations | items | mean page precision |
| --- | --- | --- |
| 1 | 12 | **0.833** |
| 2 | 16 | 0.406 |
| 3+ | 16 | 0.14–0.42 |

35 of 47 answerable gold items list exactly one accepted page; the model cites a
median of two. An answer citing two chunks is capped at 0.5 even when both
citations are correct.

| | value |
| --- | --- |
| mean *achievable* page precision given gold list sizes | 0.620 |
| mean observed | 0.501 |
| **fraction of achievable attained** | **0.803** |

**Shows:** the shortfall is part structural cap, part genuine over-citation — 22
items cited extra pages despite the gold page already ranking first. Report
0.501 against its 0.620 ceiling, or page precision at one citation (0.833).

---

## 8. Trained component: byt5-small OCR corrector

Training: local CPU, synthetic noise from `train/noise_generator.py`, every
substitution class read off real low-confidence lines in this corpus. Final
train loss 0.253, **validation loss 0.093**.

**Admission gate, chosen from the corpus.** `scripts/calibrate_correction_gate.py`
sweeps 36 gates over the stored raw/corrected pairs with no model calls
(`correction_gate_calibration.csv`):

| gate | lines kept | severe shrink (>30% chars lost) | emptied |
| --- | --- | --- | --- |
| confidence only (<90) | 100% | 5.5% | 96 |
| conf ≥ 60 | 37% | 3.3% | 35 |
| len ≥ 10 | 77% | 1.0% | 0 |
| **len ≥ 15 (chosen)** | **68%** | **0.5%** | **0** |
| conf ≥ 40, len ≥ 25 | 30% | 0.2% | 0 |

**Shows — a reportable finding in its own right: OCR confidence does not predict
whether a neural corrector damages a line; input length does.** A confidence
floor of 60 costs 63% of coverage to halve severe shrink; a length floor of 10
costs 23% to cut it 5.5× and eliminate every emptied line. The bottom confidence
tier here is chart axis labels, rotated captions, and Odia/Gujarati/Hindi pages
OCR'd with `lang: eng` — not damaged English, and so not repairable.

**Repetition containment.** Greedy decoding on a byte-level model can emit one
token to the length ceiling. Two guards: the decoder is budgeted by its input's
length rather than a flat ceiling, and a correction that repeats a character run
or word the input did not is discarded in favour of the raw line. Over the 2,930
admitted lines this reverts 73 (2.5%), cuts sub-0.5-similarity corrections from
69 to 31, and leaves median raw→corrected similarity unchanged at 0.92 — damage
removed, repairs untouched.

Correction pass: 8,181 OCR lines seen, 2,930 admitted, 2,272 changed (77.5%),
1,388 below the length floor, 38 over-width; 7.8 lines/s.

---

## 9. Latency (baseline, per question)

| Stage | median ms | p95 ms |
| --- | --- | --- |
| retrieve (incl. rerank) | 1,590 | 1,642 |
| generate | 28,604 | 34,321 |
| verify | **0.9** | 3.1 |
| **total** | **30,042** | 35,855 |

**Shows:** generation is 95% of wall clock. Verification is effectively free —
0.9 ms median, five orders of magnitude below generation — so the safety
machinery costs nothing measurable. Reranking is 5% of total but 32× the
un-reranked retrieval cost (§4); it is cheap only relative to the LLM.

Warm-cache figures: the harness memoises the embedder and cross-encoder across
questions, as a served application would. A cold first query adds ~15 s of model
loading.

Figure: `figures/latency_breakdown.png`.

---

## 10. Not measured

Three quantities report `NOT_AVAILABLE` rather than a number.

- **CER/WER** — requires the 20 hand transcriptions in `eval/ocr_gold/`; pages
  are selected and rendered. This is the only measurement that establishes
  whether the corrector is *accurate*, as distinct from §3's finding that it does
  not change downstream answers.
- **Ablation 6 (Groq)** — no `GROQ_API_KEY`; logged `SKIPPED`, never imputed.
- **An independent faithfulness judge** — same key; `judge_self_graded` is
  currently `true`.

The synthetic held-out set is development signal only and is tagged
`synthetic_holdout`: a corrector scored against the noise generator that trained
it measures whether it can invert one function, not whether it reads scans.
