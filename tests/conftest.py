"""Shared fixtures: synthetic PDFs covering each ingestion path.

The corpus itself is downloaded and is not committed, so the test suite builds
its own PDFs at runtime. Each fixture targets one routing case: a clean text
layer, an image-only page, a skewed image-only page, and a page carrying a
text layer full of encoding damage.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf

from core.config import Config

# Kept short and high-contrast so Tesseract reads it reliably at 300 DPI.
SAMPLE_HEADING = "HEAT ACTION PLAN"
SAMPLE_BODY = "Severe heat wave declared when maximum temperature reaches 45 degrees"

A4_WIDTH_PT, A4_HEIGHT_PT = 595.0, 842.0


@pytest.fixture(scope="session")
def cfg() -> Config:
    """The default configuration, unmodified."""
    return Config.load()


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a scalable font, falling back to PIL's bitmap default."""
    for candidate in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
    return ImageFont.load_default()


def render_page_image(
    lines: list[str],
    dpi: int = 300,
    rotate_deg: float = 0.0,
    start_xy: tuple[int, int] = (300, 400),
    line_spacing: int = 140,
    font_size: int = 72,
) -> Image.Image:
    """Draw text onto a blank A4-shaped page image, optionally rotated.

    Returns:
        A grayscale image at the requested DPI, white background, black text.
    """
    width = int(A4_WIDTH_PT / 72.0 * dpi)
    height = int(A4_HEIGHT_PT / 72.0 * dpi)
    image = Image.new("L", (width, height), color=255)
    draw = ImageDraw.Draw(image)
    font = _load_font(font_size)

    x, y = start_xy
    for line in lines:
        draw.text((x, y), line, fill=0, font=font)
        y += line_spacing

    if rotate_deg:
        # expand=False keeps the canvas size, matching how a skewed scan looks.
        image = image.rotate(-rotate_deg, resample=Image.BICUBIC, fillcolor=255, expand=False)
    return image


def image_to_pdf(image: Image.Image, path: Path) -> Path:
    """Wrap a page image in a PDF with no text layer, i.e. a scan."""
    buffer = io.BytesIO()
    image.convert("L").save(buffer, format="PNG")
    document = pymupdf.open()
    page = document.new_page(width=A4_WIDTH_PT, height=A4_HEIGHT_PT)
    page.insert_image(pymupdf.Rect(0, 0, A4_WIDTH_PT, A4_HEIGHT_PT), stream=buffer.getvalue())
    document.save(path)
    document.close()
    return path


def text_to_pdf(lines: list[str], path: Path, font_size: int = 14) -> Path:
    """Build a born-digital PDF with a real, searchable text layer."""
    document = pymupdf.open()
    page = document.new_page(width=A4_WIDTH_PT, height=A4_HEIGHT_PT)
    y = 100.0
    for line in lines:
        page.insert_text((72, y), line, fontsize=font_size, fontname="helv")
        y += font_size * 1.6
    document.save(path)
    document.close()
    return path


@pytest.fixture
def born_digital_pdf(tmp_path: Path) -> Path:
    """A PDF with a dense, clean text layer. Should route to the text layer."""
    body = [SAMPLE_HEADING] + [SAMPLE_BODY] * 24
    return text_to_pdf(body, tmp_path / "born_digital.pdf")


@pytest.fixture
def scanned_pdf(tmp_path: Path) -> Path:
    """An image-only PDF. Should route to OCR."""
    image = render_page_image([SAMPLE_HEADING, SAMPLE_BODY])
    return image_to_pdf(image, tmp_path / "scanned.pdf")


@pytest.fixture
def skewed_scanned_pdf(tmp_path: Path) -> Path:
    """An image-only PDF rotated by a known angle, for the deskew path."""
    image = render_page_image([SAMPLE_HEADING, SAMPLE_BODY], rotate_deg=3.5)
    return image_to_pdf(image, tmp_path / "skewed.pdf")


@pytest.fixture
def poisoned_text_layer_pdf(tmp_path: Path) -> Path:
    """A PDF whose text layer is dense but full of encoding damage.

    Density alone would accept this page; only the gibberish check rejects it.
    """
    damaged = [
        "Sxvxrx hxxt wxvx dxclxrxd whxn mxxmxm tmprtr rxchxs 45 dxgrxxs",
        "Hxxt Xctxn Plxn fr thx Dstrct f Xhmxdxbxd Mncpl Crprtn",
        "ThRsHlD tMpRtRs FoR nGgGe AnD rDdD wRnNg LvLs",
    ] * 9
    return text_to_pdf(damaged, tmp_path / "poisoned.pdf")
