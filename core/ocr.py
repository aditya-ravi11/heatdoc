"""Tesseract OCR with word-level confidence and geometry.

We deliberately use ``image_to_data`` rather than ``image_to_string``: the
confidence and bounding box of every individual word are load-bearing for the
rest of the system. Confidence drives the retrieval gate and the abstention
rule; geometry drives citation highlighting.

All boxes leaving this module have been mapped back into
:attr:`~core.schemas.CoordSpace.PDF_POINTS` via the page transform, so nothing
downstream ever has to reason about raster pixels.
"""

from __future__ import annotations

import shutil
from typing import Any

import numpy as np
import pytesseract
from pytesseract import Output

from core.config import Config
from core.logging_utils import get_logger
from core.schemas import BBox, Block, CoordSpace, Line, PageTransform, Word

log = get_logger(__name__)

TESSERACT_MISSING_MESSAGE = (
    "Tesseract OCR is not installed or not on PATH, and HeatDoc cannot read scanned "
    "pages without it.\n"
    "Install it with:\n"
    "    brew install tesseract\n"
    "If it is installed somewhere unusual, set the binary path explicitly:\n"
    "    export TESSERACT_CMD=/full/path/to/tesseract"
)

# Tesseract emits this confidence for layout rows that carry no recognised text.
_NO_TEXT_CONF = -1


def assert_tesseract_available() -> str:
    """Verify the Tesseract binary is callable.

    Returns:
        The reported Tesseract version string.

    Raises:
        RuntimeError: with installation instructions when the binary is absent
            or unusable. This is deliberately fatal: silently skipping OCR would
            produce an index that is missing exactly the scanned documents the
            project exists to handle.
    """
    import os

    explicit = os.environ.get("TESSERACT_CMD")
    if explicit:
        pytesseract.pytesseract.tesseract_cmd = explicit
    elif shutil.which(pytesseract.pytesseract.tesseract_cmd) is None:
        raise RuntimeError(TESSERACT_MISSING_MESSAGE)

    try:
        return str(pytesseract.get_tesseract_version())
    except (pytesseract.TesseractNotFoundError, OSError) as exc:
        raise RuntimeError(TESSERACT_MISSING_MESSAGE) from exc


def _tesseract_config(cfg: Config) -> str:
    """Build the Tesseract CLI flag string from config."""
    psm = int(cfg.get("ocr.psm", 3))
    oem = int(cfg.get("ocr.oem", 3))
    return f"--psm {psm} --oem {oem}"


def _conf_to_float(raw: Any) -> float:
    """Coerce Tesseract's confidence field, which varies by version, to a float."""
    try:
        return float(raw)
    except (TypeError, ValueError):
        return float(_NO_TEXT_CONF)


def run_ocr(image: np.ndarray, cfg: Config, transform: PageTransform) -> list[Block]:
    """OCR a preprocessed page image into layout blocks.

    Args:
        image: Preprocessed single-channel page image.
        cfg: Resolved configuration.
        transform: Maps the image's pixel space back to PDF points. Must be the
            transform returned by :func:`~core.preprocess.preprocess_page` for
            this same image, or citations will point at the wrong region.

    Returns:
        Blocks whose every box is in ``PDF_POINTS``, ordered by Tesseract's
        block index.

    Raises:
        RuntimeError: if Tesseract is unavailable.
    """
    assert_tesseract_available()

    try:
        data = pytesseract.image_to_data(
            image,
            lang=str(cfg.get("ocr.lang", "eng")),
            config=_tesseract_config(cfg),
            output_type=Output.DICT,
            timeout=int(cfg.get("ocr.timeout_s", 120)),
        )
    except RuntimeError as exc:  # pytesseract raises RuntimeError on timeout
        log.error("tesseract timed out on a page", extra={"error": str(exc)})
        raise

    # Words keyed by (block, paragraph, line) so we can rebuild the hierarchy.
    grouped: dict[tuple[int, int, int], list[Word]] = {}
    n = len(data["text"])

    for i in range(n):
        text = (data["text"][i] or "").strip()
        conf = _conf_to_float(data["conf"][i])
        if not text or conf == _NO_TEXT_CONF:
            continue

        pixel_box = BBox(
            float(data["left"][i]),
            float(data["top"][i]),
            float(data["left"][i] + data["width"][i]),
            float(data["top"][i] + data["height"][i]),
            CoordSpace.DESKEWED_PX,
        )
        key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
        grouped.setdefault(key, []).append(
            Word(
                text=text,
                conf=conf,
                bbox=transform.deskewed_to_pdf_points(pixel_box),
                block_id=key[0],
                line_id=key[2],
                word_id=int(data["word_num"][i]),
            )
        )

    return _assemble_blocks(grouped)


def _assemble_blocks(grouped: dict[tuple[int, int, int], list[Word]]) -> list[Block]:
    """Fold grouped words into :class:`Line` and :class:`Block` objects.

    Tesseract numbers lines within a paragraph, so a block containing several
    paragraphs would otherwise reuse line ids. We renumber lines sequentially
    within each block to keep ``(block_id, line_id)`` a unique key.
    """
    by_block: dict[int, list[tuple[tuple[int, int, int], list[Word]]]] = {}
    for key, words in grouped.items():
        by_block.setdefault(key[0], []).append((key, words))

    blocks: list[Block] = []
    for block_num in sorted(by_block):
        lines: list[Line] = []
        # Sort by paragraph then line so reading order within the block survives.
        for line_index, (_, words) in enumerate(sorted(by_block[block_num], key=lambda kv: (kv[0][1], kv[0][2]))):
            words = sorted(words, key=lambda w: w.word_id)
            for word in words:
                word.line_id = line_index
            lines.append(
                Line(
                    text=" ".join(w.text for w in words),
                    words=words,
                    bbox=BBox.union([w.bbox for w in words]),
                    block_id=block_num,
                    line_id=line_index,
                )
            )
        if not lines:
            continue
        blocks.append(
            Block(lines=lines, bbox=BBox.union([ln.bbox for ln in lines]), block_id=block_num)
        )
    return blocks


def confidence_histogram(blocks: list[Block], bins: int = 10) -> dict[str, Any]:
    """Summarise word confidences on a page.

    The noise generator in stage 4 samples its corruption rates from this
    distribution, so that synthetic training noise matches the error rate we
    actually observe on this corpus rather than an assumed one.
    """
    confs = [w.conf for b in blocks for w in b.words]
    if not confs:
        return {"count": 0, "mean": 0.0, "median": 0.0, "p10": 0.0, "histogram": [], "edges": []}
    arr = np.asarray(confs, dtype=float)
    histogram, edges = np.histogram(arr, bins=bins, range=(0.0, 100.0))
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p10": float(np.percentile(arr, 10)),
        "histogram": histogram.tolist(),
        "edges": edges.tolist(),
    }
