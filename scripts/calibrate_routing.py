#!/usr/bin/env python
"""Measure the routing signals across the corpus so the thresholds are defensible.

``ingest.routing.min_chars_per_sq_inch`` decides whether a page is read from
its text layer or sent to OCR. Rather than asserting a value, this script
reports the distribution actually observed on the corpus: if the two page
populations are well separated, the threshold can be placed in the gap and the
choice defended in the paper.

Only the text-layer probe runs here, so this is fast -- it does not rasterise
or OCR anything.

Writes ``results/routing_calibration.csv`` (one row per page) and prints a
summary.

Example:
    python scripts/calibrate_routing.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf

from core.config import Config
from core.ingest import chars_per_sq_inch, gibberish_ratio
from core.logging_utils import get_logger, setup_logging

log = get_logger(__name__)

COLUMNS = ["doc_id", "page_number", "chars_per_sq_inch", "gibberish_ratio", "width_pt", "height_pt"]


def probe_corpus(cfg: Config) -> list[dict[str, object]]:
    """Compute both routing signals for every page of every raw PDF."""
    rows: list[dict[str, object]] = []
    for pdf_path in sorted(cfg.path("paths.raw").glob("*.pdf")):
        try:
            document = pymupdf.open(pdf_path)
        except Exception as exc:  # a corrupt download should not stop calibration
            log.warning("could not open PDF", extra={"path": str(pdf_path), "error": str(exc)})
            continue
        try:
            for index in range(document.page_count):
                page = document[index]
                text = page.get_text("text")
                rows.append(
                    {
                        "doc_id": pdf_path.stem,
                        "page_number": index + 1,
                        "chars_per_sq_inch": round(
                            chars_per_sq_inch(text, float(page.rect.width), float(page.rect.height)), 3
                        ),
                        "gibberish_ratio": round(gibberish_ratio(text), 4),
                        "width_pt": round(float(page.rect.width), 1),
                        "height_pt": round(float(page.rect.height), 1),
                    }
                )
        finally:
            document.close()
    return rows


def summarize(rows: list[dict[str, object]], cfg: Config) -> None:
    """Print the density distribution and how the current threshold splits it."""
    if not rows:
        log.error("no pages probed; is data/raw/ empty?")
        return

    densities = np.array([float(r["chars_per_sq_inch"]) for r in rows])
    threshold = float(cfg["ingest.routing.min_chars_per_sq_inch"])
    max_gibberish = float(cfg["ingest.routing.max_gibberish_ratio"])
    gibberish = np.array([float(r["gibberish_ratio"]) for r in rows])

    print(f"\nPages probed: {len(rows)} across {len({r['doc_id'] for r in rows})} documents\n")
    print("chars_per_sq_inch percentiles")
    for pct in (0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100):
        print(f"  p{pct:<3} {np.percentile(densities, pct):10.2f}")

    below = int((densities < threshold).sum())
    print(f"\nThreshold min_chars_per_sq_inch = {threshold}")
    print(f"  -> OCR path:        {below:4d} pages ({below / len(rows):6.1%})")
    print(f"  -> text-layer path: {len(rows) - below:4d} pages ({1 - below / len(rows):6.1%})")

    # The gap between the near-empty and text-bearing populations is what makes
    # a threshold defensible; report its edges explicitly.
    empty_side = densities[densities < threshold]
    text_side = densities[densities >= threshold]
    if empty_side.size and text_side.size:
        print(
            f"\nSeparation gap: highest OCR-side density {empty_side.max():.2f}"
            f"  |  lowest text-side density {text_side.min():.2f}"
        )
    else:
        print("\nSeparation gap: one side is empty; the threshold may be mis-set.")

    poisoned = int(((densities >= threshold) & (gibberish > max_gibberish)).sum())
    print(f"\nDense-but-corrupted pages caught by the gibberish guard "
          f"(> {max_gibberish}): {poisoned}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--human-logs", action="store_true")
    args = parser.parse_args(argv)

    cfg = Config.load(args.config)
    setup_logging(level="WARNING", as_json=not args.human_logs)

    rows = probe_corpus(cfg)
    out_path = cfg.path("paths.results") / "routing_calibration.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    summarize(rows, cfg)
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
