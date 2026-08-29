"""Image preprocessing for pages that must be read by OCR.

Every step is individually toggleable through ``configs/*.yaml``; this module
is the subject of Ablation 1 (no preprocessing vs full preprocessing).

Geometry contract
-----------------
Exactly one step is permitted to change page geometry: deskew. Border cleanup
*paints* the margin white rather than cropping it, and denoising and
thresholding are pointwise. This keeps the mapping from OCR pixel coordinates
back to PDF points a single affine transform, which is what makes citation
highlighting trustworthy. Any future step that crops or resizes must extend
:class:`~core.schemas.PageTransform` rather than silently shifting coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from core.config import Config
from core.logging_utils import get_logger
from core.schemas import PageTransform

log = get_logger(__name__)


@dataclass
class PreprocessResult:
    """A preprocessed page image plus the geometry needed to invert it."""

    image: np.ndarray
    transform: PageTransform
    steps: list[str] = field(default_factory=list)


def _fold_angle(angle: float) -> float:
    """Fold a rectangle angle into ``(-45, 45]``.

    ``cv2.minAreaRect`` changed its reported angle range between OpenCV 4.5 and
    5.x. Folding modulo 90 is correct under either convention, so this does not
    silently break when the wheel is upgraded.
    """
    folded = angle % 90.0
    return folded - 90.0 if folded > 45.0 else folded


def _projection_sharpness(binary: np.ndarray, angle: float) -> float:
    """Sharpness of the horizontal ink profile after rotating by ``angle``.

    When a page is correctly deskewed its text lines align with image rows, so
    the row-sum profile alternates hard between line and gap. Summing squared
    first differences peaks sharply at the correct angle.
    """
    height, width = binary.shape
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(
        binary, matrix, (width, height), flags=cv2.INTER_NEAREST, borderValue=0
    )
    profile = rotated.sum(axis=1, dtype=np.float64)
    return float(((profile[1:] - profile[:-1]) ** 2).sum())


def estimate_skew_angle(gray: np.ndarray, method: str = "projection_profile", cfg: Config | None = None) -> float:
    """Estimate page skew in degrees.

    A positive angle means the page content is rotated clockwise and must be
    rotated counter-clockwise to correct it.

    Args:
        gray: Single-channel image.
        method: One of ``"projection_profile"``, ``"min_area_rect"``, ``"hough"``.
        cfg: Configuration, consulted for the projection-profile search grid.

    Returns:
        The estimated angle, or ``0.0`` when there is nothing to measure.

    Notes:
        ``projection_profile`` is the default because it is the only one of the
        three that survives a heavy scan border. ``min_area_rect`` fits a box to
        the whole ink cloud, so a black page border dominates the fit and it
        reports 0 degrees on every bordered page regardless of true skew. The
        weaker methods are retained so the preprocessing ablation can quantify
        that difference rather than assert it.

    Raises:
        ValueError: on an unknown method.
    """
    if method == "projection_profile":
        max_angle = float(cfg.get("preprocess.deskew.max_abs_angle_deg", 15.0)) if cfg else 15.0
        coarse = float(cfg.get("preprocess.deskew.coarse_step_deg", 0.5)) if cfg else 0.5
        fine = float(cfg.get("preprocess.deskew.fine_step_deg", 0.05)) if cfg else 0.05
        target_width = int(cfg.get("preprocess.deskew.search_width_px", 800)) if cfg else 800

        # Search on a downsampled copy: the angle is a global property and this
        # keeps a full grid search to well under a tenth of a second per page.
        scale = target_width / gray.shape[1]
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
        _, binary = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        mask = (binary > 0).astype(np.uint8)
        if int(mask.sum()) < 50:
            return 0.0

        coarse_grid = np.arange(-max_angle, max_angle + coarse, coarse)
        best = float(max(coarse_grid, key=lambda a: _projection_sharpness(mask, float(a))))
        fine_grid = np.arange(best - coarse, best + coarse + fine, fine)
        return float(max(fine_grid, key=lambda a: _projection_sharpness(mask, float(a))))

    if method == "min_area_rect":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        coords = cv2.findNonZero(binary)
        if coords is None or len(coords) < 50:
            return 0.0
        return _fold_angle(float(cv2.minAreaRect(coords)[-1]))

    if method == "hough":
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        min_length = max(50, gray.shape[1] // 6)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180.0, threshold=100, minLineLength=min_length, maxLineGap=20
        )
        if lines is None or lines.size == 0:
            return 0.0
        # OpenCV has returned both (N, 1, 4) and (N, 4) for HoughLinesP across
        # versions; opencv-python-headless 5.x uses the latter, and indexing
        # [:, 0] on that yields scalars rather than segments. Reshaping handles
        # both without depending on the version.
        segments = lines.reshape(-1, 4)
        angles: list[float] = []
        for x1, y1, x2, y2 in segments:
            if x2 == x1:
                continue
            theta = np.degrees(np.arctan2(float(y2 - y1), float(x2 - x1)))
            # Keep only near-horizontal segments; verticals carry no skew signal here.
            if abs(theta) <= 45.0:
                angles.append(theta)
        return float(np.median(angles)) if angles else 0.0

    raise ValueError(f"unknown deskew method: {method!r}")


def deskew(gray: np.ndarray, cfg: Config) -> tuple[np.ndarray, float, tuple[float, ...] | None]:
    """Rotate ``gray`` to correct page skew.

    Wild estimates are rejected rather than applied. Stamps, punched holes, and
    heavy scan borders routinely produce angles of tens of degrees on pages that
    are in fact straight, and rotating on that estimate destroys the page.

    Returns:
        The (possibly unmodified) image, the angle actually applied, and the
        row-major 2x3 affine mapping original pixels to output pixels, or
        ``None`` when no rotation was applied.
    """
    method = cfg.get("preprocess.deskew.method", "projection_profile")
    max_angle = float(cfg.get("preprocess.deskew.max_abs_angle_deg", 15.0))
    min_angle = float(cfg.get("preprocess.deskew.min_abs_angle_deg", 0.1))

    angle = estimate_skew_angle(gray, method, cfg)

    if abs(angle) > max_angle:
        log.warning(
            "rejecting implausible skew estimate; leaving page unrotated",
            extra={"angle_deg": round(angle, 3), "max_abs_angle_deg": max_angle, "method": method},
        )
        return gray, 0.0, None
    if abs(angle) < min_angle:
        return gray, 0.0, None

    height, width = gray.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        gray, matrix, (width, height),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255,
    )
    return rotated, float(angle), tuple(float(v) for v in matrix.flatten())


def denoise(gray: np.ndarray, cfg: Config) -> np.ndarray:
    """Suppress scanner speckle while preserving glyph edges."""
    method = cfg.get("preprocess.denoise.method", "fast_nl_means")
    strength = int(cfg.get("preprocess.denoise.strength", 7))
    if method == "fast_nl_means":
        return cv2.fastNlMeansDenoising(gray, None, h=strength, templateWindowSize=7, searchWindowSize=21)
    if method == "median":
        ksize = strength if strength % 2 == 1 else strength + 1
        return cv2.medianBlur(gray, ksize)
    raise ValueError(f"unknown denoise method: {method!r}")


def threshold(gray: np.ndarray, cfg: Config) -> np.ndarray:
    """Binarise the page.

    Adaptive methods are the default because these scans have uneven
    illumination: a global threshold tends to erase whole columns on pages that
    were photographed rather than flatbed-scanned.
    """
    method = cfg.get("preprocess.threshold.method", "adaptive_gaussian")
    block_size = int(cfg.get("preprocess.threshold.block_size", 35))
    if block_size % 2 == 0:
        block_size += 1
    c = float(cfg.get("preprocess.threshold.c", 11))

    if method == "otsu":
        _, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return out
    adaptive = {
        "adaptive_gaussian": cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        "adaptive_mean": cv2.ADAPTIVE_THRESH_MEAN_C,
    }.get(method)
    if adaptive is None:
        raise ValueError(f"unknown threshold method: {method!r}")
    return cv2.adaptiveThreshold(gray, 255, adaptive, cv2.THRESH_BINARY, block_size, c)


def clean_border(image: np.ndarray, cfg: Config) -> np.ndarray:
    """Paint the outer margin white to remove scan edges and binding shadow.

    Deliberately paints rather than crops, so page geometry is untouched.
    """
    border_px = int(cfg.get("preprocess.border_cleanup.border_px", 12))
    if border_px <= 0:
        return image
    out = image.copy()
    out[:border_px, :] = 255
    out[-border_px:, :] = 255
    out[:, :border_px] = 255
    out[:, -border_px:] = 255
    return out


def preprocess_page(image: np.ndarray, cfg: Config, dpi: float) -> PreprocessResult:
    """Run the configured preprocessing chain over one rasterised page.

    Args:
        image: The rasterised page, grayscale or BGR.
        cfg: Resolved configuration.
        dpi: DPI the page was rasterised at, recorded in the transform.

    Returns:
        The processed image, the transform needed to map OCR boxes back to PDF
        points, and the list of step names that actually ran.
    """
    steps: list[str] = []
    height, width = image.shape[:2]

    if not cfg.get("preprocess.enabled", True):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        return PreprocessResult(
            image=gray,
            transform=PageTransform(dpi=dpi, affine=None, raster_width=width, raster_height=height),
            steps=[],
        )

    work = image
    if work.ndim == 3 and cfg.get("preprocess.grayscale", True):
        work = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        steps.append("grayscale")
    elif work.ndim == 3:
        # OCR and every downstream step assume a single channel.
        work = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

    angle, affine = 0.0, None
    if cfg.get("preprocess.deskew.enabled", True):
        work, angle, affine = deskew(work, cfg)
        if affine is not None:
            steps.append("deskew")

    if cfg.get("preprocess.denoise.enabled", True):
        work = denoise(work, cfg)
        steps.append("denoise")

    if cfg.get("preprocess.threshold.enabled", True):
        work = threshold(work, cfg)
        steps.append("threshold")

    if cfg.get("preprocess.border_cleanup.enabled", True):
        work = clean_border(work, cfg)
        steps.append("border_cleanup")

    return PreprocessResult(
        image=work,
        transform=PageTransform(
            dpi=dpi, affine=affine, raster_width=width, raster_height=height,
            deskew_angle_deg=angle,
        ),
        steps=steps,
    )
