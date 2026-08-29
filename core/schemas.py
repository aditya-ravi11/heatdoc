"""Data structures shared across the HeatDoc pipeline.

Coordinate spaces
-----------------
Three different pixel/point spaces appear in this pipeline and confusing them
is the single easiest way to produce citations that look plausible but point at
the wrong part of the page:

``PDF_POINTS``
    PyMuPDF page space, 72 units per inch, origin at the top-left of the page,
    y increasing downwards. This is the canonical space. Everything persisted
    to ``data/processed/`` is stored here.
``RASTER_PX``
    Pixel space of the page rasterised at ``ingest.raster_dpi``. Related to
    ``PDF_POINTS`` by the scalar ``dpi / 72``.
``DESKEWED_PX``
    Pixel space *after* preprocessing rotated the raster. Tesseract reports its
    word boxes here. Related to ``RASTER_PX`` by an affine transform.

:class:`PageTransform` carries the information needed to map a box from
``DESKEWED_PX`` all the way back to ``PDF_POINTS``, and every OCR box goes
through it before being stored.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Iterable, Sequence

import numpy as np


class CoordSpace(str, Enum):
    """Identifies which coordinate system a :class:`BBox` is expressed in."""

    PDF_POINTS = "pdf_points"
    RASTER_PX = "raster_px"
    DESKEWED_PX = "deskewed_px"


class Route(str, Enum):
    """Which extraction path a page took."""

    TEXT_LAYER = "text_layer"
    OCR = "ocr"


@dataclass(frozen=True)
class BBox:
    """An axis-aligned rectangle tagged with its coordinate space."""

    x0: float
    y0: float
    x1: float
    y1: float
    space: CoordSpace = CoordSpace.PDF_POINTS

    @property
    def width(self) -> float:
        """Box width."""
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        """Box height."""
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        """Box area, clamped at zero for inverted boxes."""
        return max(0.0, self.width) * max(0.0, self.height)

    def corners(self) -> np.ndarray:
        """Return the four corners as a ``(4, 2)`` array, clockwise from top-left."""
        return np.array(
            [[self.x0, self.y0], [self.x1, self.y0], [self.x1, self.y1], [self.x0, self.y1]],
            dtype=np.float64,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-safe dict."""
        return {"x0": self.x0, "y0": self.y0, "x1": self.x1, "y1": self.y1, "space": self.space.value}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BBox":
        """Rebuild from :meth:`to_dict` output."""
        return cls(d["x0"], d["y0"], d["x1"], d["y1"], CoordSpace(d.get("space", "pdf_points")))

    @classmethod
    def union(cls, boxes: Sequence["BBox"]) -> "BBox":
        """Smallest axis-aligned box containing ``boxes``.

        Raises:
            ValueError: if ``boxes`` is empty or mixes coordinate spaces.
        """
        if not boxes:
            raise ValueError("cannot take the union of zero boxes")
        spaces = {b.space for b in boxes}
        if len(spaces) > 1:
            raise ValueError(f"refusing to union boxes across coordinate spaces: {spaces}")
        return cls(
            min(b.x0 for b in boxes),
            min(b.y0 for b in boxes),
            max(b.x1 for b in boxes),
            max(b.y1 for b in boxes),
            boxes[0].space,
        )


@dataclass(frozen=True)
class PageTransform:
    """Maps boxes from ``DESKEWED_PX`` back to ``PDF_POINTS``.

    Attributes:
        dpi: DPI the page was rasterised at.
        affine: Row-major 2x3 affine mapping ``RASTER_PX`` -> ``DESKEWED_PX``
            as applied by ``cv2.warpAffine``. ``None`` means identity, i.e. no
            rotation was applied.
        raster_width: Width of the raster in pixels, for sanity checks.
        raster_height: Height of the raster in pixels.
        deskew_angle_deg: The rotation actually applied, for logging and the
            preprocessing ablation. ``0.0`` when deskew was skipped or rejected.
    """

    dpi: float
    affine: tuple[float, float, float, float, float, float] | None = None
    raster_width: int = 0
    raster_height: int = 0
    deskew_angle_deg: float = 0.0

    @property
    def scale(self) -> float:
        """Points-per-pixel: multiply a raster pixel coordinate by this to get points."""
        return 72.0 / self.dpi

    def _affine_matrix(self) -> np.ndarray:
        if self.affine is None:
            return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        return np.array(self.affine, dtype=np.float64).reshape(2, 3)

    def _inverse_affine_matrix(self) -> np.ndarray:
        """Invert the 2x3 affine, mapping ``DESKEWED_PX`` -> ``RASTER_PX``."""
        m = self._affine_matrix()
        linear, translation = m[:, :2], m[:, 2]
        det = float(np.linalg.det(linear))
        if abs(det) < 1e-12:
            raise ValueError(f"page transform is singular and cannot be inverted: {self.affine}")
        inv_linear = np.linalg.inv(linear)
        return np.hstack([inv_linear, (-inv_linear @ translation).reshape(2, 1)])

    def deskewed_to_pdf_points(self, box: BBox) -> BBox:
        """Map a Tesseract box in ``DESKEWED_PX`` to ``PDF_POINTS``.

        The rotation makes the box a rotated rectangle in raster space, so the
        result is the axis-aligned bounding box of the four mapped corners.
        This is deliberately conservative: it may be slightly larger than the
        true text extent, which is the right trade-off for a highlight box.

        Raises:
            ValueError: if ``box`` is not in ``DESKEWED_PX`` or ``RASTER_PX``.
        """
        if box.space not in (CoordSpace.DESKEWED_PX, CoordSpace.RASTER_PX):
            raise ValueError(f"expected a pixel-space box, got {box.space}")
        corners = box.corners()
        if box.space is CoordSpace.DESKEWED_PX:
            inv = self._inverse_affine_matrix()
            homogeneous = np.hstack([corners, np.ones((4, 1))])
            corners = homogeneous @ inv.T
        pts = corners * self.scale
        return BBox(
            float(pts[:, 0].min()), float(pts[:, 1].min()),
            float(pts[:, 0].max()), float(pts[:, 1].max()),
            CoordSpace.PDF_POINTS,
        )

    def pdf_points_to_raster(self, box: BBox) -> BBox:
        """Map a ``PDF_POINTS`` box into ``RASTER_PX``, for drawing on a render."""
        if box.space is not CoordSpace.PDF_POINTS:
            raise ValueError(f"expected a pdf_points box, got {box.space}")
        inv_scale = 1.0 / self.scale
        return BBox(
            box.x0 * inv_scale, box.y0 * inv_scale,
            box.x1 * inv_scale, box.y1 * inv_scale,
            CoordSpace.RASTER_PX,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-safe dict."""
        d = asdict(self)
        d["affine"] = list(self.affine) if self.affine is not None else None
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PageTransform":
        """Rebuild from :meth:`to_dict` output."""
        affine = d.get("affine")
        return cls(
            dpi=d["dpi"],
            affine=tuple(affine) if affine is not None else None,
            raster_width=d.get("raster_width", 0),
            raster_height=d.get("raster_height", 0),
            deskew_angle_deg=d.get("deskew_angle_deg", 0.0),
        )


@dataclass
class Word:
    """A single token with its geometry and OCR confidence.

    Attributes:
        text: The token text.
        conf: Confidence in ``[0, 100]``. Words taken from a PDF text layer are
            assigned ``100.0``; Tesseract's ``-1`` sentinel rows are dropped
            before construction.
        bbox: Geometry, always in ``PDF_POINTS`` once persisted.
        block_id: Tesseract block index, or a synthesised one for text-layer pages.
        line_id: Line index within the block.
        word_id: Word index within the line.
    """

    text: str
    conf: float
    bbox: BBox
    block_id: int
    line_id: int
    word_id: int

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-safe dict."""
        return {
            "text": self.text, "conf": self.conf, "bbox": self.bbox.to_dict(),
            "block_id": self.block_id, "line_id": self.line_id, "word_id": self.word_id,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Word":
        """Rebuild from :meth:`to_dict` output."""
        return cls(d["text"], d["conf"], BBox.from_dict(d["bbox"]), d["block_id"], d["line_id"], d["word_id"])


@dataclass
class Line:
    """Words grouped into a single visual line."""

    text: str
    words: list[Word]
    bbox: BBox
    block_id: int
    line_id: int
    # Populated in stage 4 when the OCR corrector rewrites this line.
    corrected_text: str | None = None

    @property
    def mean_conf(self) -> float:
        """Mean OCR word confidence, 0.0 when there are no words."""
        return float(np.mean([w.conf for w in self.words])) if self.words else 0.0

    @property
    def min_conf(self) -> float:
        """Lowest single-word confidence, 0.0 when there are no words."""
        return float(min((w.conf for w in self.words), default=0.0))

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-safe dict."""
        return {
            "text": self.text, "corrected_text": self.corrected_text,
            "words": [w.to_dict() for w in self.words], "bbox": self.bbox.to_dict(),
            "block_id": self.block_id, "line_id": self.line_id,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Line":
        """Rebuild from :meth:`to_dict` output."""
        return cls(
            d["text"], [Word.from_dict(w) for w in d["words"]], BBox.from_dict(d["bbox"]),
            d["block_id"], d["line_id"], d.get("corrected_text"),
        )


@dataclass
class Block:
    """A layout block: a paragraph, a heading, or a table cell cluster."""

    lines: list[Line]
    bbox: BBox
    block_id: int
    is_heading: bool = False

    @property
    def text(self) -> str:
        """Concatenated text of the children, in reading order."""
        return "\n".join(line.text for line in self.lines)

    @property
    def corrected_or_raw_text(self) -> str:
        """Corrected text where stage 4 rewrote a line, raw text otherwise."""
        return "\n".join(line.corrected_text or line.text for line in self.lines)

    @property
    def words(self) -> list[Word]:
        """Every word beneath this node, in reading order."""
        return [w for line in self.lines for w in line.words]

    @property
    def mean_conf(self) -> float:
        """Mean OCR word confidence, 0.0 when there are no words."""
        confs = [w.conf for w in self.words]
        return float(np.mean(confs)) if confs else 0.0

    @property
    def min_conf(self) -> float:
        """Lowest single-word confidence, 0.0 when there are no words."""
        return float(min((w.conf for w in self.words), default=0.0))

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-safe dict."""
        return {
            "lines": [ln.to_dict() for ln in self.lines], "bbox": self.bbox.to_dict(),
            "block_id": self.block_id, "is_heading": self.is_heading,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Block":
        """Rebuild from :meth:`to_dict` output."""
        return cls(
            [Line.from_dict(ln) for ln in d["lines"]], BBox.from_dict(d["bbox"]),
            d["block_id"], d.get("is_heading", False),
        )


@dataclass
class RoutingDecision:
    """Why a page went down the path it did. Surfaced in the results tables."""

    route: Route
    chars_per_sq_inch: float
    gibberish_ratio: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-safe dict."""
        return {
            "route": self.route.value, "chars_per_sq_inch": self.chars_per_sq_inch,
            "gibberish_ratio": self.gibberish_ratio, "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RoutingDecision":
        """Rebuild from :meth:`to_dict` output."""
        return cls(Route(d["route"]), d["chars_per_sq_inch"], d["gibberish_ratio"], d["reason"])


@dataclass
class PageRecord:
    """Everything extracted from one page."""

    page_number: int  # 1-based, matching what a human reads off the page
    width_pt: float
    height_pt: float
    routing: RoutingDecision
    blocks: list[Block]
    transform: PageTransform | None = None
    preprocess_steps: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def words(self) -> list[Word]:
        """Every word beneath this node, in reading order."""
        return [w for b in self.blocks for w in b.words]

    @property
    def text(self) -> str:
        """Concatenated text of the children, in reading order."""
        return "\n\n".join(b.text for b in self.blocks)

    @property
    def mean_conf(self) -> float:
        """Mean OCR word confidence, 0.0 when there are no words."""
        confs = [w.conf for w in self.words]
        return float(np.mean(confs)) if confs else 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-safe dict."""
        return {
            "page_number": self.page_number, "width_pt": self.width_pt, "height_pt": self.height_pt,
            "routing": self.routing.to_dict(), "blocks": [b.to_dict() for b in self.blocks],
            "transform": self.transform.to_dict() if self.transform else None,
            "preprocess_steps": self.preprocess_steps, "timings_ms": self.timings_ms,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PageRecord":
        """Rebuild from :meth:`to_dict` output."""
        transform = d.get("transform")
        return cls(
            page_number=d["page_number"], width_pt=d["width_pt"], height_pt=d["height_pt"],
            routing=RoutingDecision.from_dict(d["routing"]),
            blocks=[Block.from_dict(b) for b in d["blocks"]],
            transform=PageTransform.from_dict(transform) if transform else None,
            preprocess_steps=d.get("preprocess_steps", []), timings_ms=d.get("timings_ms", {}),
        )


@dataclass
class DocRecord:
    """A fully processed document, as persisted to ``data/processed/{doc_id}.json``."""

    doc_id: str
    title: str
    source_path: str
    pages: list[PageRecord]
    content_hash: str
    config_hash: str
    schema_version: int = 1

    @property
    def page_count(self) -> int:
        """Number of pages in the document."""
        return len(self.pages)

    @property
    def ocr_page_count(self) -> int:
        """Number of pages that were routed to OCR."""
        return sum(1 for p in self.pages if p.routing.route is Route.OCR)

    @property
    def is_scanned(self) -> bool:
        """True when the majority of pages needed OCR."""
        return self.page_count > 0 and self.ocr_page_count > self.page_count / 2

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-safe dict."""
        return {
            "schema_version": self.schema_version, "doc_id": self.doc_id, "title": self.title,
            "source_path": self.source_path, "content_hash": self.content_hash,
            "config_hash": self.config_hash, "pages": [p.to_dict() for p in self.pages],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DocRecord":
        """Rebuild from :meth:`to_dict` output."""
        return cls(
            doc_id=d["doc_id"], title=d["title"], source_path=d["source_path"],
            pages=[PageRecord.from_dict(p) for p in d["pages"]],
            content_hash=d["content_hash"], config_hash=d["config_hash"],
            schema_version=d.get("schema_version", 1),
        )
