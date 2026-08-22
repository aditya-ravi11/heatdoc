"""PDF ingestion and per-page routing between the text layer and OCR.

The corpus mixes born-digital bulletins with photocopied and scanned action
plans, and the two need completely different treatment. Routing is decided
per *page*, not per document, because a single Heat Action Plan routinely
carries born-digital body text with scanned annexures bolted on the end.

Two signals drive the decision:

1. **Character density** -- alphanumeric characters recovered from the embedded
   text layer, normalised by page area. A near-empty text layer means the page
   is an image.
2. **Gibberish ratio** -- the share of recovered tokens that fail a
   word-shape heuristic. This catches *poisoned* text layers: PDFs that already
   carry a text layer from somebody else's poor OCR pass. Density alone would
   happily accept those and inherit their errors, so a page whose text layer
   looks like noise is re-OCRed by us.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import cv2
import numpy as np

try:
    import pymupdf
except ImportError:  # older wheels only expose the legacy name
    import fitz as pymupdf

from core.config import Config
from core.logging_utils import StageTimer, get_logger
from core.preprocess import preprocess_page
from core.ocr import run_ocr
from core.schemas import (
    BBox, Block, CoordSpace, DocRecord, Line, PageRecord, PageTransform, Route, RoutingDecision, Word,
)

log = get_logger(__name__)

POINTS_PER_INCH = 72.0
TEXT_LAYER_CONF = 100.0

_ALNUM_RE = re.compile(r"[A-Za-z0-9]")
_TOKEN_RE = re.compile(r"\S+")
_VOWEL_RE = re.compile(r"[aeiouyAEIOUY]")
_SUSPICIOUS_CHARS = re.compile(r"[�\x00-\x08\x0B\x0C\x0E-\x1F]")


def content_hash(path: str | Path) -> str:
    """SHA-256 of a file's bytes, truncated, used as the ingestion cache key."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def is_gibberish_token(token: str) -> bool:
    """Heuristic test for a token that a real document would not contain.

    Tuned to be conservative: it should fire on mojibake and failed-encoding
    output, not on legitimate abbreviations, units, or Indian place names that
    happen to be unusual English.
    """
    if _SUSPICIOUS_CHARS.search(token):
        return True

    letters = [c for c in token if c.isalpha()]
    if len(letters) < 4:
        # Too short to judge; numbers, units, and initials live here.
        return False

    alpha_share = len(letters) / len(token)
    if alpha_share < 0.5:
        # Mostly symbols wrapped around a few letters.
        return True

    word = "".join(letters)
    if not _VOWEL_RE.search(word):
        # No vowel in four or more letters: almost always encoding damage.
        return True
    if re.search(r"[bcdfghjklmnpqrstvwxz]{6,}", word.lower()):
        return True
    # Case flapping mid-word, e.g. "hEaTwAvE", is a classic mojibake signature.
    interior = word[1:]
    if len(interior) >= 5:
        switches = sum(1 for a, b in zip(interior, interior[1:]) if a.isupper() != b.isupper())
        if switches >= len(interior) * 0.6:
            return True
    return False


def gibberish_ratio(text: str) -> float:
    """Fraction of judgeable tokens in ``text`` that look like encoding damage."""
    tokens = [t for t in _TOKEN_RE.findall(text) if len([c for c in t if c.isalpha()]) >= 4]
    if not tokens:
        return 0.0
    return sum(1 for t in tokens if is_gibberish_token(t)) / len(tokens)


def chars_per_sq_inch(text: str, width_pt: float, height_pt: float) -> float:
    """Alphanumeric character density, normalised by page area."""
    area_sq_in = (width_pt / POINTS_PER_INCH) * (height_pt / POINTS_PER_INCH)
    if area_sq_in <= 0:
        return 0.0
    return len(_ALNUM_RE.findall(text)) / area_sq_in


def decide_route(text: str, width_pt: float, height_pt: float, cfg: Config) -> RoutingDecision:
    """Choose the extraction path for one page, recording why.

    The reason string is persisted and surfaced in the results tables, so a
    reviewer can audit any individual routing decision rather than trusting it.
    """
    forced = cfg.get("ingest.routing.force", None)
    density = chars_per_sq_inch(text, width_pt, height_pt)
    gibberish = gibberish_ratio(text)

    if forced in ("text_layer", "ocr"):
        return RoutingDecision(Route(forced), density, gibberish, f"forced by config to {forced}")

    min_density = float(cfg.get("ingest.routing.min_chars_per_sq_inch", 40.0))
    max_gibberish = float(cfg.get("ingest.routing.max_gibberish_ratio", 0.35))

    if density < min_density:
        return RoutingDecision(
            Route.OCR, density, gibberish,
            f"text layer too sparse ({density:.1f} < {min_density} chars/sq in)",
        )
    if gibberish > max_gibberish:
        return RoutingDecision(
            Route.OCR, density, gibberish,
            f"text layer looks corrupted ({gibberish:.2f} > {max_gibberish} gibberish ratio)",
        )
    return RoutingDecision(
        Route.TEXT_LAYER, density, gibberish,
        f"usable text layer ({density:.1f} chars/sq in, {gibberish:.2f} gibberish)",
    )


def _blocks_from_text_layer(page: "pymupdf.Page") -> list[Block]:
    """Build blocks from PyMuPDF's word list.

    ``get_text("words")`` yields ``(x0, y0, x1, y1, word, block_no, line_no,
    word_no)`` already in PDF points, which is the canonical space, so no
    transform is required on this path. Confidence is set to 100 because these
    characters were read from the file rather than guessed from pixels.
    """
    grouped: dict[tuple[int, int], list[Word]] = {}
    for x0, y0, x1, y1, text, block_no, line_no, word_no in page.get_text("words"):
        token = text.strip()
        if not token:
            continue
        grouped.setdefault((int(block_no), int(line_no)), []).append(
            Word(
                text=token,
                conf=TEXT_LAYER_CONF,
                bbox=BBox(float(x0), float(y0), float(x1), float(y1), CoordSpace.PDF_POINTS),
                block_id=int(block_no),
                line_id=int(line_no),
                word_id=int(word_no),
            )
        )

    by_block: dict[int, list[Line]] = {}
    for (block_no, line_no), words in sorted(grouped.items()):
        words = sorted(words, key=lambda w: w.word_id)
        by_block.setdefault(block_no, []).append(
            Line(
                text=" ".join(w.text for w in words),
                words=words,
                bbox=BBox.union([w.bbox for w in words]),
                block_id=block_no,
                line_id=line_no,
            )
        )

    return [
        Block(lines=lines, bbox=BBox.union([ln.bbox for ln in lines]), block_id=block_no)
        for block_no, lines in sorted(by_block.items())
    ]


def rasterize(page: "pymupdf.Page", dpi: float) -> np.ndarray:
    """Render a page to a grayscale NumPy array at the requested DPI."""
    pixmap = page.get_pixmap(dpi=int(dpi), colorspace=pymupdf.csGRAY)
    buffer = np.frombuffer(pixmap.samples, dtype=np.uint8)
    return buffer.reshape(pixmap.height, pixmap.width)


def _raster_cache_path(cfg: Config, doc_hash: str, page_number: int, dpi: float) -> Path:
    return cfg.path("paths.cache") / "rasters" / f"{doc_hash}_p{page_number:04d}_{int(dpi)}.png"


def _load_or_render(page: "pymupdf.Page", cfg: Config, doc_hash: str, page_number: int, dpi: float) -> np.ndarray:
    """Render a page, reusing a cached PNG when one exists.

    Rasterisation is a meaningful share of ingest wall-clock, and the ablation
    runner re-ingests the corpus under several preprocessing settings, so this
    cache is what keeps the full sweep tractable on a laptop.
    """
    if not cfg.get("ingest.cache_rasters", True):
        return rasterize(page, dpi)

    cache_path = _raster_cache_path(cfg, doc_hash, page_number, dpi)
    if cache_path.exists():
        cached = cv2.imread(str(cache_path), cv2.IMREAD_GRAYSCALE)
        if cached is not None:
            return cached
        log.warning("discarding unreadable raster cache entry", extra={"path": str(cache_path)})

    image = rasterize(page, dpi)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(cache_path), image)
    return image


def ingest_page(page: "pymupdf.Page", page_number: int, cfg: Config, doc_hash: str) -> PageRecord:
    """Extract one page down whichever path its content warrants."""
    width_pt, height_pt = float(page.rect.width), float(page.rect.height)
    timings: dict[str, float] = {}

    with StageTimer("ingest.text_layer_probe", log) as probe_timing:
        layer_text = page.get_text("text")
        routing = decide_route(layer_text, width_pt, height_pt, cfg)
    timings["text_layer_probe"] = probe_timing["elapsed_ms"]

    log.info(
        "page routed",
        extra={
            "page": page_number, "route": routing.route.value,
            "chars_per_sq_inch": round(routing.chars_per_sq_inch, 1),
            "gibberish_ratio": round(routing.gibberish_ratio, 3),
            "reason": routing.reason,
        },
    )

    if routing.route is Route.TEXT_LAYER:
        with StageTimer("ingest.text_layer_extract", log) as extract_timing:
            blocks = _blocks_from_text_layer(page)
        timings["extract"] = extract_timing["elapsed_ms"]
        return PageRecord(
            page_number=page_number, width_pt=width_pt, height_pt=height_pt,
            routing=routing, blocks=blocks,
            transform=PageTransform(dpi=POINTS_PER_INCH, affine=None),
            preprocess_steps=[], timings_ms=timings,
        )

    dpi = float(cfg.get("ingest.raster_dpi", 300))
    with StageTimer("ingest.rasterize", log) as raster_timing:
        image = _load_or_render(page, cfg, doc_hash, page_number, dpi)
    timings["rasterize"] = raster_timing["elapsed_ms"]

    with StageTimer("preprocess", log) as prep_timing:
        prepared = preprocess_page(image, cfg, dpi)
    timings["preprocess"] = prep_timing["elapsed_ms"]

    with StageTimer("ocr", log) as ocr_timing:
        blocks = run_ocr(prepared.image, cfg, prepared.transform)
    timings["ocr"] = ocr_timing["elapsed_ms"]

    return PageRecord(
        page_number=page_number, width_pt=width_pt, height_pt=height_pt,
        routing=routing, blocks=blocks, transform=prepared.transform,
        preprocess_steps=prepared.steps, timings_ms=timings,
    )


def ingest_document(pdf_path: str | Path, cfg: Config, doc_id: str | None = None, title: str | None = None) -> DocRecord:
    """Ingest a whole PDF into a :class:`DocRecord`.

    Args:
        pdf_path: Path to the source PDF.
        cfg: Resolved configuration.
        doc_id: Stable identifier. Defaults to the filename stem.
        title: Human-readable title. Defaults to the PDF metadata title, then
            the filename stem.

    Raises:
        FileNotFoundError: if ``pdf_path`` does not exist.
        RuntimeError: if a scanned page is encountered and Tesseract is missing.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    doc_hash = content_hash(path)
    resolved_id = doc_id or path.stem
    document = pymupdf.open(path)
    try:
        resolved_title = title or (document.metadata or {}).get("title") or path.stem
        pages = [
            ingest_page(document[i], i + 1, cfg, doc_hash)
            for i in range(document.page_count)
        ]
    finally:
        document.close()

    record = DocRecord(
        doc_id=resolved_id, title=str(resolved_title).strip() or path.stem,
        source_path=str(path), pages=pages, content_hash=doc_hash,
        config_hash=cfg.subtree_hash("ingest", "preprocess", "ocr"),
    )
    log.info(
        "document ingested",
        extra={
            "doc_id": record.doc_id, "pages": record.page_count,
            "ocr_pages": record.ocr_page_count, "is_scanned": record.is_scanned,
        },
    )
    return record
