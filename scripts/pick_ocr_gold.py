#!/usr/bin/env python
"""Choose which scanned pages to hand-transcribe as OCR ground truth.

Twenty pages is a small budget, and how they are chosen decides what the CER
number means. Two obvious approaches are both wrong:

* **Worst pages first** measures the corrector only where it is most likely to
  fail, and where much of the damage is uncorrectable anyway -- chart axes and
  rotated captions that no amount of language modelling recovers.
* **Random pages** overwhelmingly draws from the clean mode. Half this corpus's
  OCR lines sit at 87% confidence or better, so a random twenty would mostly
  measure text that needed no correction.

This samples across confidence bands instead, so the held-out set spans the
range the corrector actually meets, and prefers pages dense in real prose over
pages that are mostly figures. It also renders each page to
``eval/ocr_gold/pages/`` so transcription can be done from the image without
reopening the PDFs.

Example:
    python scripts/pick_ocr_gold.py
    python scripts/pick_ocr_gold.py --count 20 --render
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from core.config import Config, set_global_seeds
from core.logging_utils import get_logger, setup_logging
from core.schemas import Route
from core.store import iter_docs

log = get_logger(__name__)

# Confidence bands and how many pages to draw from each. Weighted toward the
# middle, which is where correction is both possible and needed.
BANDS: tuple[tuple[str, float, float, float], ...] = (
    ("very_low", 0.0, 55.0, 0.20),
    ("low", 55.0, 75.0, 0.30),
    ("medium", 75.0, 88.0, 0.30),
    ("high", 88.0, 100.1, 0.20),
)


@dataclass
class PageCandidate:
    """One OCR page, scored for transcription value."""

    doc_id: str
    page_number: int
    mean_conf: float
    word_count: int
    line_count: int
    prose_ratio: float

    @property
    def band(self) -> str:
        for name, low, high, _ in BANDS:
            if low <= self.mean_conf < high:
                return name
        return "high"

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id, "page_number": self.page_number,
            "mean_conf": round(self.mean_conf, 1), "word_count": self.word_count,
            "line_count": self.line_count, "prose_ratio": round(self.prose_ratio, 3),
            "band": self.band,
        }


def collect_candidates(cfg: Config, min_words: int = 60) -> list[PageCandidate]:
    """Score every OCR page in the corpus.

    Args:
        min_words: Pages below this are skipped -- a page with 20 words gives
            almost no signal for the transcription effort it costs.
    """
    out: list[PageCandidate] = []
    for doc in iter_docs(cfg):
        for page in doc.pages:
            if page.routing.route is not Route.OCR:
                continue
            words = page.words
            if len(words) < min_words:
                continue
            text = " ".join(w.text for w in words)
            if not text:
                continue
            alpha = sum(c.isalpha() or c.isspace() for c in text)
            out.append(PageCandidate(
                doc_id=doc.doc_id, page_number=page.page_number,
                mean_conf=float(np.mean([w.conf for w in words])),
                word_count=len(words),
                line_count=sum(len(b.lines) for b in page.blocks),
                prose_ratio=alpha / len(text),
            ))
    return out


def pick(candidates: list[PageCandidate], count: int, seed: int) -> list[PageCandidate]:
    """Draw ``count`` pages spread across the confidence bands.

    Within a band, pages are ranked by prose ratio then word count: a page of
    running text yields far more correctable characters per minute of
    transcription than a page of table fragments.
    """
    rng = np.random.default_rng(seed)
    chosen: list[PageCandidate] = []
    by_band: dict[str, list[PageCandidate]] = {name: [] for name, *_ in BANDS}
    for c in candidates:
        by_band[c.band].append(c)

    for name, _low, _high, share in BANDS:
        pool = sorted(by_band[name], key=lambda c: (-c.prose_ratio, -c.word_count))
        want = max(1, round(count * share)) if pool else 0
        # Take from the top of the pool, but spread across documents so the set
        # is not three pages from one booklet.
        seen_docs: dict[str, int] = {}
        for c in pool:
            if len(chosen) >= count:
                break
            if sum(1 for x in chosen if x.band == name) >= want:
                break
            if seen_docs.get(c.doc_id, 0) >= 3:
                continue
            seen_docs[c.doc_id] = seen_docs.get(c.doc_id, 0) + 1
            chosen.append(c)

    # Backfill if some band was thin.
    if len(chosen) < count:
        remaining = [c for c in sorted(candidates, key=lambda c: (-c.prose_ratio, -c.word_count))
                     if c not in chosen]
        chosen.extend(remaining[:count - len(chosen)])
    return chosen[:count]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--render", action="store_true",
                        help="Also render each chosen page to eval/ocr_gold/pages/")
    parser.add_argument("--human-logs", action="store_true")
    args = parser.parse_args(argv)

    cfg = Config.load(args.config)
    setup_logging(level="WARNING", as_json=not args.human_logs)
    seed = int(cfg.get("seed", 42))
    set_global_seeds(seed)

    candidates = collect_candidates(cfg)
    if not candidates:
        print("no OCR pages found; run scripts/ingest_all.py first", file=sys.stderr)
        return 1

    chosen = pick(candidates, args.count, seed)
    gold_dir = Path(str(cfg.get("eval.ocr_gold_dir", "eval/ocr_gold")))
    if not gold_dir.is_absolute():
        from core.config import REPO_ROOT
        gold_dir = REPO_ROOT / gold_dir
    gold_dir.mkdir(parents=True, exist_ok=True)

    manifest = [c.to_dict() for c in chosen]
    (gold_dir / "selection.json").write_text(json.dumps({
        "count": len(chosen), "seed": seed,
        "candidate_pages": len(candidates),
        "method": "stratified by OCR confidence band, ranked by prose ratio within band, "
                  "capped at 3 pages per document",
        "bands": {name: {"low": low, "high": high, "share": share} for name, low, high, share in BANDS},
        "pages": manifest,
    }, indent=2))

    print(f"\n{len(candidates)} OCR pages considered; {len(chosen)} selected for transcription\n")
    print(f"{'#':>3}  {'band':<9} {'conf':>5}  {'words':>5}  {'prose':>5}  file to create")
    for i, c in enumerate(chosen, start=1):
        print(f"{i:>3}  {c.band:<9} {c.mean_conf:>5.1f}  {c.word_count:>5}  {c.prose_ratio:>5.2f}  "
              f"{c.doc_id}__p{c.page_number}.txt")

    counts: dict[str, int] = {}
    for c in chosen:
        counts[c.band] = counts.get(c.band, 0) + 1
    print(f"\nband coverage: {counts}")
    print(f"selection written to {gold_dir / 'selection.json'}")

    if args.render:
        import pymupdf
        pages_dir = gold_dir / "pages"
        pages_dir.mkdir(exist_ok=True)
        raw_dir = cfg.path("paths.raw")
        dpi = float(cfg.get("ingest.view_dpi", 150))
        for c in chosen:
            pdf = raw_dir / f"{c.doc_id}.pdf"
            if not pdf.exists():
                continue
            with pymupdf.open(pdf) as doc:
                page = doc[c.page_number - 1]
                page.get_pixmap(dpi=int(dpi)).save(
                    pages_dir / f"{c.doc_id}__p{c.page_number}.png")
        print(f"rendered page images to {pages_dir}")

    print("\nTranscribe each page into eval/ocr_gold/<name>.txt, then run: python -m eval.run_all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
