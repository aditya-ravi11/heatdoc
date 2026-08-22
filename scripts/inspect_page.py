#!/usr/bin/env python
"""Render a processed page with its stored boxes drawn on top.

This is the end-to-end check that the coordinate chain is correct. Every box in
``data/processed/`` is stored in PDF points; this script renders the original
page afresh, maps those points back into raster pixels, and draws them. If the
transform is right the boxes sit exactly on the words. If it is wrong the boxes
are visibly displaced, which no unit test on synthetic pages can fully rule out.

Example:
    python scripts/inspect_page.py --doc delhi_heat_action_plan_2024_25 --page 12
    python scripts/inspect_page.py --doc <id> --page 3 --level line --out /tmp/p3.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf

from core.config import Config
from core.ingest import rasterize
from core.logging_utils import get_logger, setup_logging
from core.schemas import BBox, PageRecord, PageTransform
from core.store import load_doc

log = get_logger(__name__)

# BGR colours, keyed by confidence band.
COLOR_HIGH = (0, 170, 0)
COLOR_MEDIUM = (0, 165, 255)
COLOR_LOW = (0, 0, 255)
COLOR_BLOCK = (200, 80, 0)


def _colour_for(conf: float, low: float, medium: float) -> tuple[int, int, int]:
    if conf < low:
        return COLOR_LOW
    if conf < medium:
        return COLOR_MEDIUM
    return COLOR_HIGH


def draw_boxes(page: PageRecord, image: np.ndarray, level: str, cfg: Config) -> np.ndarray:
    """Draw a page's stored boxes onto a freshly rendered raster.

    Args:
        page: The processed page record.
        image: Freshly rendered raster of the same page.
        level: ``"word"``, ``"line"``, or ``"block"``.
        cfg: Configuration, for the confidence colour bands.

    Returns:
        A BGR image with boxes drawn.
    """
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    dpi = float(cfg.get("ingest.raster_dpi", 300))
    # Boxes are stored in PDF points; map them into this raster's pixel space.
    render_transform = PageTransform(dpi=dpi)
    low = float(cfg.get("ocr.low_conf_threshold", 60.0))
    medium = (low + 100.0) / 2.0

    def rect(box: BBox) -> tuple[int, int, int, int]:
        px = render_transform.pdf_points_to_raster(box)
        return int(px.x0), int(px.y0), int(px.x1), int(px.y1)

    for block in page.blocks:
        if level == "block":
            x0, y0, x1, y1 = rect(block.bbox)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), COLOR_BLOCK, 3)
            continue
        for line in block.lines:
            if level == "line":
                x0, y0, x1, y1 = rect(line.bbox)
                cv2.rectangle(canvas, (x0, y0), (x1, y1), _colour_for(line.mean_conf, low, medium), 2)
                continue
            for word in line.words:
                x0, y0, x1, y1 = rect(word.bbox)
                cv2.rectangle(canvas, (x0, y0), (x1, y1), _colour_for(word.conf, low, medium), 2)
    return canvas


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--doc", required=True, help="Document id (the processed JSON stem)")
    parser.add_argument("--page", type=int, required=True, help="1-based page number")
    parser.add_argument("--level", choices=["word", "line", "block"], default="word")
    parser.add_argument("--out", default=None, help="Output PNG path")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)

    cfg = Config.load(args.config)
    setup_logging(level="WARNING", as_json=False)

    record = load_doc(cfg, args.doc)
    if record is None:
        log.error("no processed document; run scripts/ingest_all.py first", extra={"doc_id": args.doc})
        return 1

    matches = [p for p in record.pages if p.page_number == args.page]
    if not matches:
        log.error(
            "page not found",
            extra={"doc_id": args.doc, "page": args.page, "available_pages": record.page_count},
        )
        return 1
    page = matches[0]

    document = pymupdf.open(record.source_path)
    try:
        raster = rasterize(document[args.page - 1], float(cfg.get("ingest.raster_dpi", 300)))
    finally:
        document.close()

    canvas = draw_boxes(page, raster, args.level, cfg)
    out_path = Path(args.out) if args.out else cfg.path("paths.results") / f"inspect_{args.doc}_p{args.page}_{args.level}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)

    print(f"doc          {record.doc_id}")
    print(f"page         {page.page_number} of {record.page_count}")
    print(f"route        {page.routing.route.value}  ({page.routing.reason})")
    print(f"preprocess   {', '.join(page.preprocess_steps) or 'none'}")
    if page.transform:
        print(f"deskew       {page.transform.deskew_angle_deg:+.2f} deg")
    print(f"blocks/lines/words   {len(page.blocks)} / "
          f"{sum(len(b.lines) for b in page.blocks)} / {len(page.words)}")
    print(f"mean confidence      {page.mean_conf:.1f}")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
