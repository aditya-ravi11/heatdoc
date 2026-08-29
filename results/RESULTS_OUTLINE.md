# Results outline

What each measurement shows, and what it does not support. Numbers come from
`results/ablations.csv`, `results/metrics.csv` and `results/ocr_metrics.json`;
each file records the git commit, config hash and seed of the run that produced
it.

This is an outline of findings, not paper prose.

---

## 0. Reading these numbers

The gold set is **19 questions, 15 answerable**. That is small. Every proportion
below carries a bootstrap confidence interval in `ablations.csv`, and most
between-arm differences are inside those intervals. Where a difference is not
separable, this outline says so rather than ranking the arms.

A second caveat applies to anything labelled *faithfulness*: by default the
judge is `llama3.2:3b`, the same model that produced the answers. Every results
row records `judge_model` and `judge_self_graded` for this reason. Treat the
faithfulness column as indicative only; the metrics that do not depend on a
judge — retrieval recall, citation precision, abstention rates, latency — carry
the analysis.

---

## 1. Corpus and per-page routing

**What it shows.** Routing per page rather than per document is necessary, not a
refinement.

| Measure | Value |
| --- | --- |
| Documents | 34 |
| Pages | 875 |
| Pages routed to OCR | 288 (32.9%) |
| Documents that are *fully* scanned | 2 |
| Indexed chunks | 1,056 (29% from OCR) |
| OCR words captured with confidence and geometry | 206,398 |

**The point.** Only 2 of 34 documents are wholly scanned, yet a third of all
pages needed OCR. Document-level classification would have mislabelled the
mixed majority — born-digital reports with scanned annexures, figure pages, and
stamped covers. `results/figures/corpus_routing.png`.

**Supporting detail.** Word confidence over the 50,003 OCR words is strongly
bimodal: p25 = 49, p50 = 93. Half of all OCR *lines* fall below 90% mean
confidence. This distribution is what the noise generator samples from, and it
is the reason correction is applied selectively rather than to everything.

---

## 1b. Ablation 1 — image preprocessing

**What it shows.** Thresholding is the whole story, and it trades reported
confidence for text recall. Deskew and denoise are near no-ops on this corpus.

16 sampled OCR pages, 8 arms, 0 page failures. `results/preprocessing_ablation.csv`.

| Arm | mean conf | words/page | vs baseline |
| --- | --- | --- | --- |
| **full_preprocessing** | 73.28 | **368.8** | — |
| no_deskew | 73.03 | 369.7 | conf −0.25, words +0.9 |
| deskew_hough | 73.03 | 369.7 | conf −0.25, words +0.9 |
| deskew_min_area_rect | 72.68 | 371.9 | conf −0.60, words +3.1 |
| no_denoise | 72.04 | 374.1 | conf −1.24, words +5.3 |
| no_threshold | 81.74 | 224.1 | conf **+8.46**, words **−144.7** |
| no_preprocess | 81.58 | 216.8 | conf **+8.30**, words **−152.0** |
| deskew_only | 81.79 | 216.5 | conf **+8.51**, words **−152.3** |

**Finding 1 — the arms split cleanly in two, on thresholding alone.** Every arm
that keeps adaptive thresholding reads ~369 words per page at ~73% confidence;
every arm without it reads ~219 words at ~81.7%. Nothing else moves either
number appreciably.

**Finding 2 — this is a confidence/recall trade, not an improvement.** Removing
thresholding *raises* mean confidence by 8.5 points while *losing 40% of the
text*. Tesseract reports higher confidence when it reads less: thresholding
recovers faint characters on degraded scans and reads them less certainly.
Reporting confidence alone would have made "no preprocessing" look like the
winning configuration. For a retrieval system the direction is clear — text that
is never extracted can never be retrieved — but **the direction is an argument,
not a measurement.** Only CER against hand-transcribed pages settles it, and
that column currently reads `n/a`.

**Finding 3 — deskew does nothing here, and that is a corpus fact.** All three
estimators agree, and `deskew_hough` produces numbers identical to `no_deskew`
because it estimates below the 0.1° application floor on every sampled page.
Measured skew on these scans is ~0.1°; they were digitised from flatbed scans
rather than photographed. The deskew machinery is still load-bearing for the
coordinate chain (its affine transform is what maps OCR boxes back to PDF
points), but on this corpus it is not improving OCR.

**A bug this ablation caught.** The `hough` estimator shipped broken and would
crash on any page: it indexed `lines[:, 0]` assuming OpenCV's `(N, 1, 4)`
`HoughLinesP` return shape, but `opencv-python-headless` 5.x returns `(N, 4)`,
so the index yielded scalars and unpacking raised `TypeError`. It sat latent
because the config default is `projection_profile` and nothing else ever
selected the alternatives. Worth reporting as method: a configuration option the
system advertised did not work, and only running the ablation revealed it.

---

## 2. Ablation 3 — retrieval configuration

**What it shows.** Reranking is what makes retrieval work here; fusion alone
does not.

| Arm | R@1 | R@5 | R@10 | MRR | p50 latency |
| --- | --- | --- | --- | --- | --- |
| dense only | 0.533 | 0.800 | 0.867 | 0.665 | 43 ms |
| BM25 only | 0.667 | 1.000 | 1.000 | 0.774 | 32 ms |
| hybrid, no rerank | 0.600 | 0.933 | 1.000 | 0.741 | 47 ms |
| **hybrid + rerank** | **0.800** | **1.000** | **1.000** | **0.889** | 1,481 ms |

**Three findings.**

1. **BM25 alone beats hybrid-without-reranking** (MRR 0.774 vs 0.741). RRF
   fusion *hurt* before reranking was applied. The gold set is threshold-heavy —
   exact tokens like `40`, `4.5`, `Section 3.2` — which is BM25's strength, and
   mixing in a weaker dense ranking diluted it. This contradicts the usual
   assumption that hybrid retrieval dominates its components, and it is
   corpus-specific: it should be reported as such, not generalised.

2. **The cross-encoder recovers and then exceeds it** (MRR 0.889). Reranking is
   doing the work that fusion alone did not.

3. **That gain costs 30–45× in latency** (1,481 ms vs 33–49 ms) for +0.13 R@1.
   Whether that trade is worth making depends on the deployment, and the
   evidence for both sides is in the table.

**Caveat.** n = 15 answerable questions. The R@5 = 1.000 entries mean every
answerable question had its source page in the top five, which is a ceiling
effect — a harder or larger gold set would separate the arms better at k = 5.

`results/figures/retrieval_curves.png`.

---

## 3. Ablation 4 — OCR confidence gate

**What it shows.** A null result.

| Arm | R@1 | MRR |
| --- | --- | --- |
| confidence gate on | 0.800 | 0.889 |
| confidence gate off | 0.800 | 0.889 |

**The point.** The gate changed nothing measurable on this gold set. The
explanation is in the index: only 10% of chunks fall below the 65% confidence
floor, and none of them is the top-ranked chunk for any gold question. The gate
is a safety mechanism whose cost is zero here and whose benefit this gold set
cannot demonstrate.

**What would be needed to test it properly.** Questions whose only supporting
evidence sits on a low-confidence page. `fac_003` is the single gold entry of
that shape (its NDMA source is an OCR page at ~65% confidence); one question is
not enough to move an aggregate. This is a gap in the gold set, not evidence
that the gate is useless — and it should be described that way.

---

## 4. Ablation 5 — verification and abstention

**What it shows.** Perfect abstention discrimination, and a clean null result
for verification.

| Arm | numeric match | citation precision | faithful | true abst. | false abst. |
| --- | --- | --- | --- | --- | --- |
| baseline | 0.852 | 1.000 | 0.800 | **1.000** | **0.000** |
| no_verify | 0.852 | n/a (not run) | 0.800 | 1.000 | 0.000 |
| verify_strict_abstain | 0.852 | 1.000 | 0.800 | 1.000 | 0.000 |

n = 15 answerable, 4 unanswerable. `numeric_match` 95% bootstrap CI
[0.630, 1.000] over the 9 items that state expected numbers.

**Finding 1 — abstention separates the two classes completely.** All 4
unanswerable questions were declined and all 15 answerable ones were answered.
Note *how* the four were declined: two by the pre-generation similarity gate
(`weak_retrieval`, ~3 s, no LLM call) and two by the model itself
(`model_abstained`, ~25 s). The two the gate caught are the plainly
out-of-corpus ones; the two it missed are the adversarial entries deliberately
written to sit close to the corpus — a threshold for Reykjavik, and one for
Chennai in 2031. **The cheap similarity gate does not catch topically-adjacent
questions; grounded generation does.** That is a defensible division of labour
and worth stating as such, rather than claiming the gate handles everything.

**Finding 2 — verification changed nothing measurable.** All three arms score
identically. Citation precision is 1.000, meaning verification found no
unsupported claim to strip, so `no_verify` had nothing to differ on. On this
gold set verification is neither helping nor hurting.

The honest reading: this shows verification is **not costly**, not that it is
unnecessary. Demonstrating its value needs questions where the model actually
produces an unsupported claim, and the 15 answerable entries here did not
provoke one. A larger or adversarially-written gold set is the way to test it.

**Finding 3 — two bugs found by reading these numbers, not the code.** Both are
worth reporting as method, because in each case an ablation arm behaving
impossibly is what exposed them.

*The first:* the initial sweep abstained on 7 of 15 answerable questions. The
per-item `abstain_reason` column showed all 7 as `schema_invalid`, and the logs
showed 34 of 42 schema failures were the question-echo guard — `llama3.2:3b`
put the question in the `claims` field, was rejected, repeated the mistake on
retry, and a sound answer was discarded. The guard was right to reject (a
question-shaped claim shares most of its content words with the evidence that
answers it, so overlap checks pass and citation precision inflates); the remedy
was wrong. Repairing rather than rejecting moved false abstention 0.467 → 0.067,
numeric match 0.407 → 0.741, faithfulness 0.625 → 0.786.

*The second:* after that fix, `no_verify` scored **higher** than `baseline` on
numeric match (0.852 vs 0.741) — verification should never make answers worse.
Tracing the one failing claim showed `missing_numbers=['37']` against a page
that visibly contains 37. The cause was in the document, not the model:
PyMuPDF extracts `37°C` as `370 C`, the degree sign dropping and its digits
merging with the number. The same Surat page yields 370, 520, 410, 510, 330,
400, 270, 320 and 430 — every temperature on it. Numeric containment was
therefore failing on temperature values corpus-wide, which is exactly the
content this system exists to answer about. Recovering the reading on the
evidence side only, and narrowly, restored baseline to 0.852 / 1.000 / 0.000.

**Why this belongs in the paper.** A document-encoding artifact silently
defeated a correctness check, and it was discoverable only because an ablation
arm scored better than the baseline in a way that made no sense. Per-item
abstention reasons and per-claim verdicts are what made both diagnosable; a
single aggregate rate would have hidden them.

`results/figures/abstention_rates.png`, `results/figures/answer_quality.png`.

---

## 5. Latency

Measured on a clean machine with nothing else running. An earlier run had the
test suite executing concurrently and reported 3,290 ms where the clean figure
is 1,481 ms; those numbers were discarded rather than published with a caveat.

**Retrieval, per arm (p50 / p95, ms):**

| Arm | p50 | p95 |
| --- | --- | --- |
| BM25 only | 33 | 38 |
| dense only | 46 | 946 |
| hybrid, no rerank | 49 | 54 |
| hybrid + rerank | 1,481 | 2,316 |

**Full pipeline, per stage (baseline arm, ms):**

| Stage | p50 | p95 |
| --- | --- | --- |
| retrieve | 1,600 | 1,924 |
| generate | 25,460 | 29,986 |
| verify | **1** | **2** |
| **total** | **26,925** | **31,560** |

**Finding 1 — verification is free.** 1 ms against a 26,925 ms total: four
orders of magnitude below generation. The case for keeping the verification
stage is therefore not a cost-benefit trade at all. Whatever it buys, it buys
for nothing.

**Finding 2 — generation dominates completely**, at 95% of wall clock. This is
what justifies running Ablations 1, 3 and 4 with no LLM call: those arms finish
in seconds rather than the ~12 minutes a generation arm takes, and the full
sweep lands in ~36 minutes instead of hours.

**Finding 3 — reranking is the only meaningful retrieval cost**, 1,481 ms
against 33–49 ms for every other configuration. Against a 25 s generation step
it disappears; in a retrieval-only deployment it would be the dominant cost, and
the R@1 gain of +0.13 would have to justify it.

**Two engineering faults found while measuring latency**, both of which would
have corrupted this table:

1. The query embedder was rebuilt from disk on every call. Retrieval measured
   5,240 ms; memoising it gives 16 ms without reranking. The table would have
   been reporting model loading rather than retrieval.
2. FAISS and PyTorch each bundle their own OpenMP runtime and the process aborts
   when the second initialises. Measured on this machine, it survives only at
   `OMP_NUM_THREADS=1`. The failure is import-order dependent and therefore
   intermittent — the worst kind for a long sweep.

**Reproducibility note.** This run's quality metrics are identical to the
previous one to three decimal places (numeric 0.852, citation precision 1.000,
faithfulness 0.800, abstention 1.000/0.000) despite different machine load,
which is the fixed seeds and temperature 0 behaving as intended. Only latency
moved.

`results/figures/latency_breakdown.png`.

---

## 6. OCR error rate — NOT AVAILABLE

`results/ocr_metrics.json` reads `NOT_AVAILABLE`, and the corresponding figure
renders an explicit "NOT AVAILABLE" panel rather than plotting a zero.

**Why there is no number.** CER and WER require the 20 hand-transcribed pages in
`eval/ocr_gold/`, which do not exist yet. The synthetic held-out set is
deliberately not substituted: a corrector trained on `noise_generator.py` and
scored against the same generator measures whether it can invert one Python
function, not whether it repairs Tesseract.

**What exists instead.** `scripts/pick_ocr_gold.py` has selected the 20 pages,
stratified across confidence bands (4 very low / 6 low / 6 medium / 4 high,
spanning 12 documents) and rendered them for transcription. Worst-first
selection would have measured only uncorrectable chart axes; random selection
would have drawn mostly from the clean mode.

**Consequence for the paper.** Ablation 2 (raw vs corrected text) is also
`SKIPPED`, because with no trained corrector the two texts are identical and the
comparison is vacuous. Both rows are recorded as skipped with their reason. This
is the honest state: the trained component is built, tested and integrated, but
its effect on real OCR is unmeasured.

---

## 7. Ablation 6 — LLM backend: SKIPPED

`SKIPPED: no GROQ_API_KEY`. No number is imputed from the local arm.

**Why it is worth running.** Every generation-side weakness measured so far is
plausibly model-capability-bound: the schema failures, the question echoing, and
the faithfulness self-grading problem all involve a 3B model. Adding the key and
re-running fills this row *and* gives an independent judge for the faithfulness
column, which is currently self-graded.

---

## Open threats to validity

1. **Gold set size.** 19 questions, 15 answerable. Most ablation differences are
   inside their bootstrap intervals.
2. **Self-graded faithfulness.** Judge and generator are the same model by
   default. Recorded in every row; fixed by supplying a Groq key.
3. **No real OCR ground truth yet.** Sections 6 and Ablation 2 are unmeasured.
4. **Corpus skew.** 17 of 34 documents are IMD bulletins; municipal advisories
   are 4. Retrieval results are weighted toward IMD phrasing.
5. **Only 2 fully-scanned documents.** Per-page routing still yields 288 OCR
   pages, but document-level scanned/born-digital claims rest on a very small
   sample.
6. **The confidence-gate null result is untested rather than disproven.** The
   gold set contains almost no questions whose only evidence is low-confidence.
