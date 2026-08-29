"""Preprocessing tests, with emphasis on deskew robustness.

The comparison in :func:`test_projection_profile_survives_a_scan_border` is
also a reportable result: it quantifies why the default deskew method was
chosen, rather than leaving that choice as an assertion in the paper.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from core.config import Config
from core.preprocess import (
    _fold_angle, clean_border, estimate_skew_angle, preprocess_page, threshold,
)

from tests.conftest import render_page_image

BODY_LINES = ["HEAT ACTION PLAN"] + [
    "Severe heat wave declared when maximum temperature reaches 45 degrees"
] * 6

# The rendered fixture carries about half a degree of inherent skew from
# rasterising text at this size, so exact-angle assertions allow for it.
ANGLE_TOLERANCE_DEG = 0.75


def _page(angle: float, with_border: bool = False) -> np.ndarray:
    """Render a test page, optionally with a heavy scan border and a stamp."""
    image = render_page_image(BODY_LINES, rotate_deg=0.0 if with_border else angle)
    if not with_border:
        return np.array(image.convert("L"))

    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, image.width - 1, image.height - 1], outline=0, width=25)
    draw.ellipse([1500, 2400, 2300, 2900], outline=0, width=18)
    rotated = image.rotate(-angle, resample=Image.BICUBIC, fillcolor=255)
    return np.array(rotated.convert("L"))


@pytest.mark.parametrize("angle", [0.0, 1.0, 3.5, -2.0, 7.0, -6.5, 11.0])
def test_projection_profile_recovers_known_skew(angle: float) -> None:
    estimated = estimate_skew_angle(_page(angle), "projection_profile")
    assert estimated == pytest.approx(angle, abs=ANGLE_TOLERANCE_DEG)


@pytest.mark.parametrize("angle", [3.5, -6.5, 11.0])
def test_projection_profile_survives_a_scan_border(angle: float) -> None:
    """The default method must still find the angle on a bordered, stamped page.

    ``min_area_rect`` fits a rotated box to the entire ink cloud. A full-page
    black border is the largest structure on the page, so the fit locks to the
    page edges and reports ~0 degrees no matter how skewed the text is. This
    test pins both halves of that comparison.
    """
    bordered = _page(angle, with_border=True)

    profile_estimate = estimate_skew_angle(bordered, "projection_profile")
    rect_estimate = estimate_skew_angle(bordered, "min_area_rect")

    assert profile_estimate == pytest.approx(angle, abs=ANGLE_TOLERANCE_DEG)
    # The weaker method collapses to roughly zero and misses the real skew.
    assert abs(rect_estimate) < 1.0
    assert abs(rect_estimate - angle) > 2.0


def test_angle_folding_is_convention_independent() -> None:
    """OpenCV changed minAreaRect's angle range between 4.5 and 5.x."""
    assert _fold_angle(-89.51) == pytest.approx(0.49)
    assert _fold_angle(-86.01) == pytest.approx(3.99)
    assert _fold_angle(-1.51) == pytest.approx(-1.51)
    assert _fold_angle(0.0) == pytest.approx(0.0)
    assert _fold_angle(89.0) == pytest.approx(-1.0)


def test_blank_page_yields_no_angle() -> None:
    blank = np.full((1000, 800), 255, dtype=np.uint8)
    assert estimate_skew_angle(blank, "projection_profile") == 0.0
    assert estimate_skew_angle(blank, "min_area_rect") == 0.0


def test_unknown_deskew_method_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown deskew method"):
        estimate_skew_angle(_page(0.0), "definitely_not_a_method")


def test_projection_profile_search_is_bounded_by_config(cfg: Config) -> None:
    """``max_abs_angle_deg`` bounds the search grid for the default method.

    This method therefore cannot return a wild estimate: it can only fail to
    correct skew that lies outside the configured range. The rejection clamp
    below exists for the two unbounded estimators, not for this one.
    """
    bounded = cfg.with_override("preprocess.deskew.max_abs_angle_deg", 2.0)
    estimate = estimate_skew_angle(_page(7.0), "projection_profile", bounded)
    assert abs(estimate) <= 2.0


def test_implausible_angle_is_rejected_and_page_left_alone(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wild estimate must be discarded, not applied.

    ``min_area_rect`` and ``hough`` are unbounded and do return nonsense on
    pages dominated by borders or ruled tables. Rotating a page by such an
    estimate destroys it, so the clamp is the guard that matters. The estimator
    is stubbed here so the guard is tested directly rather than via an image
    engineered to provoke it.
    """
    import core.preprocess as preprocess_module

    monkeypatch.setattr(preprocess_module, "estimate_skew_angle", lambda *a, **k: 47.3)
    strict = cfg.with_override("preprocess.deskew.method", "min_area_rect")
    result = preprocess_page(_page(0.0), strict, dpi=300.0)

    assert "deskew" not in result.steps
    assert result.transform.affine is None
    assert result.transform.deskew_angle_deg == 0.0


def test_negligible_angle_skips_the_resample(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """Below the minimum angle, rotating costs an interpolation pass for nothing."""
    import core.preprocess as preprocess_module

    monkeypatch.setattr(preprocess_module, "estimate_skew_angle", lambda *a, **k: 0.02)
    result = preprocess_page(_page(0.0), cfg, dpi=300.0)

    assert "deskew" not in result.steps
    assert result.transform.affine is None


def test_border_cleanup_paints_rather_than_crops(cfg: Config) -> None:
    """Cropping would invalidate every stored coordinate, so it must not happen."""
    image = _page(0.0, with_border=True)
    cleaned = clean_border(image, cfg)

    assert cleaned.shape == image.shape
    border_px = int(cfg["preprocess.border_cleanup.border_px"])
    assert (cleaned[:border_px, :] == 255).all()
    assert (cleaned[-border_px:, :] == 255).all()
    assert (cleaned[:, :border_px] == 255).all()
    assert (cleaned[:, -border_px:] == 255).all()


def test_disabled_steps_are_not_recorded(cfg: Config) -> None:
    """The ablation switches must actually switch things off."""
    off = (
        cfg.with_override("preprocess.deskew.enabled", False)
        .with_override("preprocess.denoise.enabled", False)
        .with_override("preprocess.threshold.enabled", False)
        .with_override("preprocess.border_cleanup.enabled", False)
    )
    result = preprocess_page(_page(3.5), off, dpi=300.0)
    assert result.steps == ["grayscale"] or result.steps == []
    assert result.transform.affine is None


def test_full_chain_records_every_step(cfg: Config) -> None:
    result = preprocess_page(_page(3.5), cfg, dpi=300.0)
    assert "deskew" in result.steps
    assert "denoise" in result.steps
    assert "threshold" in result.steps
    assert "border_cleanup" in result.steps
    assert result.transform.dpi == 300.0
    assert result.transform.affine is not None


def test_preprocessing_preserves_image_dimensions(cfg: Config) -> None:
    """Only deskew may touch geometry, and it must not resize the canvas."""
    image = _page(3.5)
    result = preprocess_page(image, cfg, dpi=300.0)
    assert result.image.shape == image.shape


def test_threshold_produces_a_binary_image(cfg: Config) -> None:
    binary = threshold(_page(0.0), cfg)
    assert set(np.unique(binary)).issubset({0, 255})


def test_unknown_threshold_method_is_rejected(cfg: Config) -> None:
    bad = cfg.with_override("preprocess.threshold.method", "nope")
    with pytest.raises(ValueError, match="unknown threshold method"):
        threshold(_page(0.0), bad)


class TestSkewEstimatorsAgree:
    """All three estimators must work and agree on a known skew.

    The Hough branch shipped broken: it indexed ``lines[:, 0]`` assuming
    OpenCV's (N, 1, 4) return shape, but opencv-python-headless 5.x returns
    (N, 4), so the index yielded scalars and unpacking raised TypeError. Only
    the default projection_profile method was ever exercised, so the fault sat
    latent until the preprocessing ablation selected the others. These tests
    exercise every method the config offers.
    """

    ANGLE = 3.0

    def _page(self, rotate: float = 0.0):
        import cv2
        import numpy as np

        img = np.full((900, 700), 255, np.uint8)
        for i in range(8):
            cv2.putText(img, "Heat Wave Action Plan 2024", (40, 90 + i * 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 2)
        if rotate:
            matrix = cv2.getRotationMatrix2D((350, 450), rotate, 1.0)
            img = cv2.warpAffine(img, matrix, (700, 900), borderValue=255)
        return img

    @pytest.mark.parametrize("method", ["projection_profile", "min_area_rect", "hough"])
    def test_estimator_recovers_a_known_skew(self, method: str, cfg: Config) -> None:
        from core.preprocess import estimate_skew_angle

        estimated = estimate_skew_angle(self._page(self.ANGLE), method, cfg)
        assert estimated == pytest.approx(-self.ANGLE, abs=0.3), (
            f"{method} estimated {estimated:.3f} for a {self.ANGLE} degree rotation"
        )

    @pytest.mark.parametrize("method", ["projection_profile", "min_area_rect", "hough"])
    def test_estimator_returns_near_zero_on_a_straight_page(self, method: str, cfg: Config) -> None:
        from core.preprocess import estimate_skew_angle

        assert abs(estimate_skew_angle(self._page(), method, cfg)) < 0.5

    @pytest.mark.parametrize("method", ["projection_profile", "min_area_rect", "hough"])
    def test_deskew_returns_the_full_tuple_for_every_method(self, method: str, cfg: Config) -> None:
        """preprocess_page unpacks three values; a bare return crashes ingestion."""
        from core.preprocess import deskew

        scoped = cfg.with_override("preprocess.deskew.method", method)
        result = deskew(self._page(self.ANGLE), scoped)

        assert isinstance(result, tuple) and len(result) == 3
        image, angle, affine = result
        assert image.ndim == 2
        assert isinstance(angle, float)
        assert affine is None or len(affine) == 6

    @pytest.mark.parametrize("method", ["projection_profile", "min_area_rect", "hough"])
    def test_every_configured_method_survives_a_full_page_pass(self, method: str, cfg: Config) -> None:
        from core.preprocess import preprocess_page

        scoped = cfg.with_override("preprocess.deskew.method", method)
        result = preprocess_page(self._page(self.ANGLE), scoped, dpi=300.0)

        assert result.image.ndim == 2
        assert result.transform.dpi == 300.0
