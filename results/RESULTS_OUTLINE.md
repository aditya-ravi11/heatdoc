# Results outline

What each measurement shows, and what it does not support. Numbers come from
`results/ablations.csv`, `results/metrics.csv`, `results/ocr_metrics.json`,
`results/correction_report.json` and `results/correction_gate_calibration.csv`.
Every file records the git commit, config hash and seed of the run that produced
it.

**This is an outline of findings, not paper prose.**

Run: 11 arms, 600 per-item rows, 60 gold questions. Ten arms from the
03:14–06:04 sweep; `raw_ocr_text` re-run afterwards against its own index and
merged (provenance in `run_card.json` → `merged_arms`).

---

## 0. Reading these numbers

The gold set is **60 questions — 47 answerable, 13 unanswerable** (numeric 15,
table 12, factual 20, unanswerable 13). Every proportion in `ablations.csv`
carries a bootstrap 95% CI. **Most between-arm differences sit inside those
intervals.** Where a difference is not separable, this outline says so instead
of ranking the arms.

Three arms share config hash `40210671ace6` — `retrieval_hybrid_rerank`,
`confidence_gate_on`, `baseline`. That is correct, not an error: all three are
the default configuration, measured in three different roles.

**Faithfulness is self-graded.** The judge is `llama3.2:3b`, the model that
produced the answers. Every row records `judge_model` and `judge_self_graded`.
Treat that column as indicative only. The judge-free metrics — retrieval recall,
citation precision, abstention rates, latency — carry the analysis.

---

## 1. Corpus and per-page routing

**Shows:** routing per *page* rather than per document is necessary, not a refinement.

| Measure | Value |
| --- | --- |
| Documents | 34 |
| Pages | 875 |
| Pages routed to OCR | 288 (32.9%) |
| Documents *fully* scanned | 2 |
| Indexed chunks | 1,053 corrected / 1,056 raw |
| OCR words with confidence + geometry | 206,398 |

Only 2 of 34 documents are wholly scanned, yet 33% of pages need OCR. A
document-level flag would mis-handle the mixed majority.

Figure: `results/figures/corpus_routing.png`. Calibration: `results/routing_calibration.csv`.

---

## 1b. Ablation 1 — image preprocessing (16 sampled OCR pages, 8 arms)

Run separately from `eval.run_all`: each arm re-OCRs the pages, so it cannot
share the harness. `results/preprocessing_ablation.csv`.

| Arm | mean conf | words/page | CER |
| --- | --- | --- | --- |
| full preprocessing | 73.28 | **368.8** | n/a |
| no preprocessing | 81.58 | 216.8 | n/a |
| no deskew | 73.03 | 369.7 | n/a |
| deskew only | 81.79 | 216.5 | n/a |
| no denoise | 72.04 | **374.1** | n/a |
| no threshold | 81.74 | 224.1 | n/a |
| deskew (Hough) | 73.03 | 369.7 | n/a |
| deskew (minAreaRect) | 72.68 | 371.9 | n/a |

**Shows: binarisation is the whole of the preprocessing effect, and the
confidence/yield trade-off runs the opposite way to the usual warning.** The
arms *with* thresholding read ~152 more words per page (+70%, 217 → 369) at 8.5
fewer confidence points. Every arm that drops thresholding collapses to the
same ~217 words and ~81.6 confidence.

The standard caution is that a configuration can raise confidence by erasing
faint characters. Here the *higher*-confidence arms are the ones reading less,
so the caution applies to the no-threshold arms. **Whether the extra 152
words/page are recovered text or noise cannot be settled without CER** (§9).
Report the trade-off; do not rank these arms.

**Deskew does nothing measurable on this corpus, for two separate reasons.**

Measured skew over the 16 sampled pages:

| estimator | pages with \|angle\| > 0.01° | mean \|angle\| | max \|angle\| |
| --- | --- | --- | --- |
| projection profile (default) | 16/16 | 0.053° | 0.100° |
| Hough | **0/16** | 0.000° | 0.000° |
| minAreaRect | 8/16 | 0.341° | 1.255° |

- The pages are barely skewed. The default estimator reports 0.05°, one fine
  grid step, which is a sub-pixel rotation. `no_deskew` differs from full
  preprocessing by −0.25 confidence and +0.9 words/page.
- **Hough returns exactly 0.000 on every page, and the mechanism is diagnostic,
  not a null.** With `minLineLength = width/6 = 413 px`, the only segments long
  enough to qualify are table rules and page borders, which are axis-aligned:
  53/61, 760/762 and 207/207 near-horizontal segments measured exactly 0.000° on
  three inspected pages. Text baselines, which carry the skew signal, are far
  shorter and are excluded. `deskew_hough` is therefore *identical* to
  `no_deskew` by construction on this corpus.

This is what the weaker estimators were retained to quantify: Hough is not
merely worse here, it is inapplicable, and the reason is measurable.

---

## 2. Ablation 3 — retrieval (no LLM in any arm)

| Arm | R@1 | R@5 | R@10 | MRR | median ms |
| --- | --- | --- | --- | --- | --- |
| dense only | 0.489 | 0.809 | 0.851 | 0.632 | 44 |
| BM25 only | 0.468 | 0.787 | 0.894 | 0.617 | **33** |
| hybrid, no rerank | 0.532 | 0.894 | 0.915 | 0.685 | 48 |
| **hybrid + rerank** | **0.723** | **0.957** | **0.957** | **0.837** | 1,519 |

**Shows:** cross-encoder reranking is the single largest lever in the pipeline —
MRR 0.685 → 0.837, R@1 0.532 → 0.723 — and costs **32× retrieval latency**
(48 ms → 1,519 ms). Fusion alone beats either retriever alone; reranking beats
fusion by more than fusion beats its parts.

**Correction to an earlier claim.** On the 19-question set BM25 alone appeared to
beat hybrid fusion. At n=60 it is the **worst** arm (MRR 0.617 vs 0.685). The
earlier set was threshold-heavy and favoured exact lexical matching. *This is the
first of two conclusions the small gold set got wrong — see §8.*

Figure: `results/figures/retrieval_curves.png`.

---

## 3. Ablation 4 — OCR confidence gate

Recall@1, recall@5 and MRR are **identical** with the gate on and off (0.723 /
0.957 / 0.837). That is not evidence the gate does nothing:

| | gate on | gate off |
| --- | --- | --- |
| OCR chunks in top-10 (summed over 60 questions) | **97** | 118 |
| lowest top-chunk mean confidence | **89.6** | 65.0 |
| items with a different `top_score` | 1 / 60 | — |
| items with a different `first_hit_rank` | **0 / 60** | — |

**Shows:** the gate demonstrably down-weights low-confidence passages — it
removes 21 OCR chunks from the top-10 and lifts the worst top-ranked chunk's
confidence from 65.0 to 89.6 — but on this question set it never changed *which*
page ranked first, so recall and MRR cannot move.

**Do not report this as "no effect."** Report it as measured: the gate changes
what is surfaced, not what is ranked first, at n=60.

---

## 4. Ablation 2 — OCR correction (corrected vs raw text)

The headline result, and it is **negative**.

| Metric | corrected | raw | Δ | corrected 95% CI | raw inside CI? |
| --- | --- | --- | --- | --- | --- |
| recall@1 | 0.723 | 0.723 | +0.000 | — | — |
| MRR | 0.837 | 0.833 | +0.004 | — | — |
| numeric match | 0.601 | **0.674** | −0.072 | [0.406, 0.776] n=23 | yes |
| fuzzy match | 0.468 | **0.489** | −0.021 | [0.340, 0.617] n=47 | yes |
| content recall | 0.553 | **0.577** | −0.024 | [0.448, 0.652] n=47 | yes |
| citation precision | 0.979 | **1.000** | −0.021 | [0.938, 1.000] n=48 | yes |
| faithfulness | **0.841** | 0.778 | +0.063 | [0.705, 0.955] n=44 | yes |
| false abstention | 0.064 | **0.043** | +0.021 | — | — |
| true abstention | 0.769 | **0.923** | −0.154 | — | — |

**Shows:** the trained corrector produces **no measurable downstream benefit** on
this corpus. The raw-text value falls inside the corrected arm's 95% CI on
*every* metric, so none of these differences is distinguishable from zero at
n=60. The directional tendency is mildly negative on answer quality and mildly
positive on self-graded faithfulness.

**What this does and does not license.**
- Supported: "correction did not improve end-to-end answer quality here."
- **Not** supported: "correction makes answers worse." No delta clears its CI.
- **Not** supported: any claim about correction *accuracy*. That needs CER
  against hand transcriptions, which is `NOT_AVAILABLE` (§9).

**Why the effect is small despite large text changes.** The two indexes return
different top-5 pages on 25/60 questions and different top-5 evidence text on
37/60 — the corpora genuinely differ. But the cross-encoder absorbs it: across
two different corrected indexes, BM25 top-scores moved on 60/60 questions while
the reranked arm changed rank on **0/60**. The reranker is robust to the
corrector's edits, which is itself a finding.

---

## 5. Ablation 5 — verification and abstention

| Arm | numeric | fuzzy | content recall | citation precision | false abst. | true abst. |
| --- | --- | --- | --- | --- | --- | --- |
| baseline (verify on, strip) | 0.601 | 0.468 | 0.553 | 0.979 | 0.064 | 0.769 |
| no verification | **0.630** | **0.489** | **0.574** | not computed | **0.043** | 0.769 |
| strict (abstain not strip) | 0.601 | 0.468 | 0.553 | 0.979 | 0.064 | 0.769 |

**Shows a real trade-off:** verification *costs* answer quality (numeric 0.630 →
0.601) and adds one false abstention (3 vs 2 of 47), in exchange for enforcing
the citation contract. Both deltas are inside their CIs.

**`verify_strict_abstain` is degenerate on this data, and provably so.** Strip
and abstain can only diverge on an answer holding *both* a supported and an
unsupported claim. That state occurred **0 / 60 times**: `llama3.2:3b` emitted a
single claim on 41 of 46 answers, and stripping the only claim leaves 0 supported
claims, below `min_supported_claims: 1`, which abstains anyway. The two arms
differ only in the logged label (`abstained_after_stripping` vs `abstained`).

Report the mechanism, not the null. The arm would separate only on multi-claim
answers, which this model rarely produces.

**Citation contract holds:** 46 answered items, **0** with zero citations.

Figure: `results/figures/abstention_rates.png`, `results/figures/answer_quality.png`.

---

## 6. Citation page precision needs a denominator

Raw value is **0.501**. Reported bare it reads as "half the citations are wrong."
It is not.

| n_citations | items | mean page precision |
| --- | --- | --- |
| 1 | 12 | **0.833** |
| 2 | 16 | 0.406 |
| 3+ | 16 | 0.14–0.42 |

35 of 47 answerable gold items list **exactly one** accepted page; the model
cites a median of **two**. An answer citing two chunks is capped at 0.5 even when
both citations are correct.

| | value |
| --- | --- |
| mean *achievable* page precision given gold list sizes | 0.620 |
| mean observed | 0.501 |
| **fraction of achievable attained** | **0.803** |

**Shows:** the shortfall is part structural cap, part genuine over-citation — 22
items cited extra pages *despite the gold page already ranking first*. Report
0.501 against its 0.620 ceiling, or report page precision at one citation
(0.833). Never report 0.501 alone.

---

## 7. Latency (baseline, per question)

| Stage | median ms | p95 ms |
| --- | --- | --- |
| retrieve (incl. rerank) | 1,590 | 1,642 |
| generate | 28,604 | 34,321 |
| verify | **0.9** | 3.1 |
| **total** | **30,042** | 35,855 |

**Shows:** generation is 95% of wall clock. Verification is free — 0.9 ms
median, five orders of magnitude below generation — so the safety machinery
costs nothing measurable. Reranking is 5% of total but 32× the un-reranked
retrieval cost (§2); it is cheap only relative to the LLM.

**These are warm-cache figures.** The harness memoises the embedder and
cross-encoder across questions, which is what a served application does too. A
cold `scripts/ask.py` invocation pays roughly 15 s of model loading on top —
observed 17.2 s retrieve on the first query versus a 1.59 s warm median. Quote
the warm numbers for steady-state cost and say so; do not quote them as
first-query latency.

Figure: `results/figures/latency_breakdown.png`.

---

## 8. The trained component: gate and guard, both corpus-derived

`scripts/calibrate_correction_gate.py` sweeps 36 gates over the stored
raw/corrected pairs with **no model calls**. Output:
`results/correction_gate_calibration.csv`.

| gate | lines kept | severe shrink (>30% chars lost) | emptied |
| --- | --- | --- | --- |
| none (conf<90 only) | 100% | 5.5% | 96 |
| conf ≥ 60 | 37% | 3.3% | 35 |
| **len ≥ 10** | **77%** | **1.0%** | **0** |
| len ≥ 15 (chosen) | 68% | 0.5% | 0 |
| conf ≥ 40, len ≥ 25 | 30% | 0.2% | 0 |

**Shows — and this is a reportable finding in its own right: OCR confidence does
not predict whether a neural corrector damages a line; input length does.** A
confidence floor of 60 costs 63% of coverage to halve severe shrink; a length
floor of 10 costs 23% to cut it 5.5× and eliminate every emptied line.
`apply_above_conf` is retained but set to 0 and documented as
measured-unnecessary.

**Second failure mode — repetition collapse.** With a flat `max_new_tokens: 192`,
greedy decoding on a byte-level model ran to the ceiling emitting one token:

| raw | corrected |
| --- | --- |
| `\|___ 35] KERALA AND MAHE` | 192 underscores |
| `e Tow sia szcNveleil` | `Towards Northeast Northeast Northeast…` |

Longest repeat-run in real raw OCR here is 28 characters; corrected output
reached 192 — exactly the ceiling. Fixed at source (decoder budgeted by its
input length) plus an `is_degenerate` fallback to raw text. Retrospectively the
guard reverts 73 of 2,930 corrections (2.5%), cuts sub-0.5-similarity
corrections from 69 to 31, and leaves median similarity unchanged at 0.92 —
damage removed, repairs untouched.

Correction pass under the final gate: 8,181 OCR lines seen, 2,930 sent, 2,272
changed (77.5%), 1,388 skipped by the gate, 38 over-width; 7.8 lines/s, 377 s.

---

## 9. Deliberately not measured

Three things report `NOT_AVAILABLE` rather than a number.

- **CER/WER** — needs the 20 hand transcriptions in `eval/ocr_gold/`; pages are
  already selected and rendered. **This is the only measurement that can settle
  whether the corrector is accurate**, as opposed to §4's finding that it does
  not help downstream. Without it, §4 is the whole of the corrector's evaluation.
- **Ablation 6 (Groq)** — no `GROQ_API_KEY`. Logged `SKIPPED`, never imputed.
- **An independent faithfulness judge** — same key. Currently
  `judge_self_graded=True`.

Ablation 1 (§1b) reports CER as `n/a` for the same reason: none of the 16
sampled pages carries a transcription, so its confidence and word-yield columns
are proxies and are labelled as such in the CSV.

---

## 10. Methodological note — four defects found by reading results, not code

Worth a paragraph in the paper, because each produced *plausible* numbers.

1. **Ablation 2 measured nothing.** `run_all` loaded one index at startup and
   passed it to every arm, so the arm that was supposed to index raw text
   queried the corrected index and reproduced the baseline to three decimals
   under a different config hash. Detected by noticing ten metrics matching
   exactly, not by reading the code.
2. **The first fix was incomplete and the guard confirmed it.** Giving the arm
   its own `paths.index` and asserting the *path* differed passed — the path did
   differ — while the loaded data did not. A config check cannot catch this;
   the guard now asserts identity of the loaded index object.
3. **The corrector was deleting content** (§8), found by inspecting the
   most-changed lines rather than aggregate change rate.
4. **An analysis of my own was invalid** — comparing chunks by `row_id` across
   two indexes with different chunk counts (1,052 vs 1,056) diffed misaligned
   passages and produced a confident "61% of chunks rewritten, median similarity
   0.024." At the line level, the correct unit, median similarity is 0.919.

**Transferable lesson:** in an ablation harness, identical numbers across arms
that differ in configuration are a defect signature, not a null result. Assert
on the data the arm actually consumed, never on the configuration it declared.

A second lesson from §2 and §4: the 19-question gold set produced **two**
conclusions that did not survive expansion to 60 — that BM25 beat hybrid fusion,
and a numeric-match figure of 0.741 (n=9 numeric questions) that is 0.601 at
n=23. Neither was a bug; both were small-n noise reported with too much
confidence.
