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

## 2. Ablation 3 — retrieval configuration

**What it shows.** Reranking is what makes retrieval work here; fusion alone
does not.

| Arm | R@1 | R@5 | R@10 | MRR | p50 latency |
| --- | --- | --- | --- | --- | --- |
| dense only | 0.533 | 0.800 | 0.867 | 0.665 | 43 ms |
| BM25 only | 0.667 | 1.000 | 1.000 | 0.774 | 32 ms |
| hybrid, no rerank | 0.600 | 0.933 | 1.000 | 0.741 | 47 ms |
| **hybrid + rerank** | **0.800** | **1.000** | **1.000** | **0.889** | 1,508 ms |

**Three findings.**

1. **BM25 alone beats hybrid-without-reranking** (MRR 0.774 vs 0.741). RRF
   fusion *hurt* before reranking was applied. The gold set is threshold-heavy —
   exact tokens like `40`, `4.5`, `Section 3.2` — which is BM25's strength, and
   mixing in a weaker dense ranking diluted it. This contradicts the usual
   assumption that hybrid retrieval dominates its components, and it is
   corpus-specific: it should be reported as such, not generalised.

2. **The cross-encoder recovers and then exceeds it** (MRR 0.889). Reranking is
   doing the work that fusion alone did not.

3. **That gain costs 30–45× in latency** (1,508 ms vs 32–47 ms) for +0.13 R@1.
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

*(Filled from the current `ablations.csv`; see that file for the intervals.)*

**What it shows.** Verification cost nothing in answer quality and the
abstention behaviour is driven by generation, not by the verification stage.

Key comparisons to draw from the table:

- `baseline` vs `no_verify`: whether disabling verification changes numeric
  match, citation precision, or coverage.
- `baseline` vs `verify_strict_abstain`: stripping an unsupported claim versus
  withholding the whole answer.
- Abstention: true-abstention rate on the 4 unanswerable questions against
  false-abstention rate on the 15 answerable ones.

**The finding that mattered most.** In the first full sweep, 7 of 15 answerable
questions abstained. The per-item `abstain_reason` column identified all 7 as
`schema_invalid`, and the logs showed 34 of 42 schema failures were the
question-echo guard: `llama3.2:3b` filled the `claims` field with the question
instead of a statement, was rejected, repeated the mistake on retry, and the
answer was discarded — even though its `answer` field held a sound sentence.

The guard itself was right. A question-shaped claim shares most of its content
words with the evidence that answers it, so overlap checks pass and citation
precision is inflated. The remedy was wrong. `repair_question_echo` now
substitutes the model's own answer sentence for the echoed claim text on the
final attempt, keeping the evidence ids, after which verification still has to
confirm it against the cited chunks.

**Why this belongs in the paper.** It is a concrete instance of a strict output
contract converting a recoverable formatting failure into a total loss of
coverage, and of the per-item abstention reasons being what made it
diagnosable. A single aggregate "abstention rate" would have hidden it.

`results/figures/abstention_rates.png`, `results/figures/answer_quality.png`.

---

## 5. Latency

**What it shows.** Where the wall clock goes, per stage.

- Retrieval without reranking: ~16 ms warm.
- Retrieval with the cross-encoder: ~1,500 ms.
- Generation on local `llama3.2:3b`: ~20,000–28,000 ms, dominating everything.
- Verification: ~1–2 ms, negligible.

**The point.** Verification is effectively free, so the argument for it is not a
cost-benefit trade. Generation dominates, which is why the retrieval-only
ablations are run without an LLM at all — that decision is what makes the sweep
finish in ~35 minutes rather than hours.

**Also worth reporting.** Two engineering faults found while measuring, both of
which would have corrupted this table:

1. The query embedder was being reloaded from disk on every call. Retrieval was
   5,240 ms; memoising it made it 16 ms. The latency table would otherwise have
   been reporting model loading, not retrieval.
2. FAISS and PyTorch each bundle their own OpenMP runtime, and the process
   aborts when the second initialises. Measured on this machine, it survives
   only at `OMP_NUM_THREADS=1`. The failure is import-order dependent and
   therefore intermittent.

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
