# Hand-transcribed ground truth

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
