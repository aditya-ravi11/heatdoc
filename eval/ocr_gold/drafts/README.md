# Draft transcriptions — NOT ground truth until verified

Each `<doc_id>__p<page>.txt` here is a **model-produced first pass** over the
matching image in `../pages/`. It exists to turn transcription from typing into
proofreading, nothing more.

**Nothing in this directory is read by `eval.run_all`.** CER and WER resolve
only against `eval/ocr_gold/*.txt`, one level up. That separation is deliberate:
a draft that has not been checked against the page is not ground truth, and a
CER computed against one would measure agreement between two models rather than
accuracy against the page.

## Workflow

1. Open `../pages/<name>.png` beside `drafts/<name>.txt`.
2. Read every line against the image. Fix what is wrong.
   - Transcribe what is **printed**, including the source document's own typos.
   - One line per visual line. Do not reflow paragraphs.
   - Leave out figure interiors that a reader cannot resolve; note them as
     `[figure]` on their own line.
3. Move the corrected file up one level:
   `mv drafts/<name>.txt ../<name>.txt`
4. `python -m eval.run_all` — CER/WER now report against the pages you verified.

## Describing this in the paper

If you verify every line against the image, the honest description is
*model pre-annotated, verified line by line by the author* — a normal
annotation method, and one worth stating plainly. It is not "hand-transcribed
from scratch", and a set that was only spot-checked should say so.
