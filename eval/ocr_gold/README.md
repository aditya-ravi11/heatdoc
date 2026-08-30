# OCR ground truth

**Start at `drafts/`.** Every page in `pages/` already has a model-produced
first pass in `drafts/`, so the work is proofreading rather than typing. Read
`drafts/README.md` for the workflow and for how to describe the method
honestly in the paper.

Nothing in `drafts/` is read by `eval.run_all`; CER and WER resolve only
against verified `*.txt` files in this directory.

## Page selection

`pick_ocr_gold.py` stratifies by OCR confidence, which on this corpus also
selects pages that are low-confidence for reasons unrelated to OCR difficulty.
Two classes are now excluded automatically, on corpus-measured thresholds:

- **Repetitive/decorative** pages — a "Notes" sheet of dot leaders scored a
  distinct-line ratio of 0.07 against a corpus p05 of 0.91. Tesseract reads the
  leaders as `CERRO ERROR EERE REO...`, so a dictionary check does not catch it;
  repetition does.
- **Non-English** pages — Gujarati and Hindi pages OCR'd with `lang: eng` score
  7.3% and 8.1% on common English words, against ≥18.0% for every English page.

A third class the selector cannot detect is **handwriting**, and one such page
was removed by hand — see `drafts/*.EXCLUDE.md`. Check the rendered images
before transcribing.

**Mixed-language pages still pass**, because their English portion carries the
score. Three do: two Ahmedabad posters and one AIDMI article are part English,
part Gujarati or Marathi. The drafts transcribe the English and mark the rest.
Decide whether to include those pages before computing CER.

---

## Original note



The paper's headline CER/WER numbers come from here, and **only** from here.

## Why this cannot be skipped

The correction model is trained on synthetic noise produced by
`train/noise_generator.py`. Scoring it against that same generator measures
whether the model can invert one Python function — not whether it repairs real
Tesseract output. Any number computed that way is reported tagged
`synthetic_holdout` and is development signal only.

## What to produce

Twenty scanned pages, transcribed by hand. For each, one file:

    eval/ocr_gold/<doc_id>__p<page>.txt

containing the true text of that page, in reading order, one line per visual
line. Match what is printed on the page — do not fix the source document's own
typos, and do not reflow paragraphs.

## Which pages to transcribe

Run this to list the highest-value candidates — real OCR pages, ranked so the
set spans the confidence range rather than clustering at one end:

```bash
python scripts/pick_ocr_gold.py
```

Transcribing twenty pages that are all badly damaged would measure the
corrector only where it is most likely to fail; twenty clean ones would measure
nothing at all. The script samples across bands for that reason.

## Once the files exist

```bash
python -m eval.run_all
```

picks them up automatically and fills the CER/WER rows in
`results/metrics.csv`. Until then those rows read `NOT_AVAILABLE` rather than
carrying a synthetic number.
