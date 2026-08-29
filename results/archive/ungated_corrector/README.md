# Archived run: ungated corrector, invalid Ablation 2

Full sweep of 2026-08-30 00:23-02:39, kept for one reason only: it is the
"corrector applied to every OCR line below conf 90" condition, and the
gated run replaces it. Comparing the two gives the before/after for the
correction gate.

**Ablation 2 in this file is invalid and must not be quoted.** The
`raw_ocr_text` arm shared `data/index` with the baseline. `chunk.use_corrected_text`
is consumed by the chunker at index-build time, not at query time, so the arm
re-ran the baseline under a different config hash: identical to three decimals
on recall@1, recall@5, MRR, numeric match, fuzzy match, content recall,
citation precision, faithfulness, false-abstention rate, and schema retries.
The index on disk was built at 00:06 and never rebuilt during the sweep.

Fixed by giving the arm its own `paths.index: data/index_raw`, plus a preflight
guard in `eval/run_all.py` that refuses to run it against the default index.

Valid in this file: all six retrieval arms, and the generation arms
`baseline`, `no_verify`, `verify_strict_abstain` -- all measured against the
ungated corrected index.
