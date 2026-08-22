"""Coordinate-space round-trip tests.

This is the highest-consequence invariant in the project. Every citation the
system produces is a bounding box, and a box that is subtly wrong looks
completely plausible in the UI while pointing at the wrong text. These tests
pin the transform chain: raster pixels -> deskewed pixels -> PDF points.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from core.schemas import BBox, CoordSpace, PageTransform


def test_identity_transform_is_pure_dpi_scaling() -> None:
    """With no rotation, mapping to points is just multiplying by 72/dpi."""
    transform = PageTransform(dpi=300.0, affine=None)
    box = BBox(300.0, 600.0, 600.0, 900.0, CoordSpace.DESKEWED_PX)
    result = transform.deskewed_to_pdf_points(box)

    assert result.space is CoordSpace.PDF_POINTS
    assert result.x0 == pytest.approx(72.0)
    assert result.y0 == pytest.approx(144.0)
    assert result.x1 == pytest.approx(144.0)
    assert result.y1 == pytest.approx(216.0)


def test_pdf_points_round_trips_through_raster() -> None:
    """points -> raster -> points must be the identity under no rotation."""
    transform = PageTransform(dpi=300.0, affine=None)
    original = BBox(72.0, 144.0, 200.0, 260.0, CoordSpace.PDF_POINTS)

    raster = transform.pdf_points_to_raster(original)
    assert raster.space is CoordSpace.RASTER_PX

    recovered = transform.deskewed_to_pdf_points(
        BBox(raster.x0, raster.y0, raster.x1, raster.y1, CoordSpace.RASTER_PX)
    )
    assert recovered.x0 == pytest.approx(original.x0)
    assert recovered.y0 == pytest.approx(original.y0)
    assert recovered.x1 == pytest.approx(original.x1)
    assert recovered.y1 == pytest.approx(original.y1)


@pytest.mark.parametrize("angle", [-12.0, -3.5, -0.5, 0.5, 3.5, 12.0])
def test_rotated_transform_inverts_a_known_point(angle: float) -> None:
    """A point pushed through the deskew affine maps back to where it started.

    ``cv2.getRotationMatrix2D`` produces the same matrix the preprocessing step
    hands to ``warpAffine``, so this exercises the exact transform used in
    production rather than a re-derivation of it.
    """
    width, height = 2480, 3508
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    transform = PageTransform(
        dpi=300.0, affine=tuple(float(v) for v in matrix.flatten()),
        raster_width=width, raster_height=height, deskew_angle_deg=angle,
    )

    original_px = np.array([812.0, 1140.0, 1.0])
    rotated_px = matrix @ original_px

    # A degenerate box around the rotated point maps back to the original point.
    degenerate = BBox(rotated_px[0], rotated_px[1], rotated_px[0], rotated_px[1], CoordSpace.DESKEWED_PX)
    result = transform.deskewed_to_pdf_points(degenerate)

    expected_x_pt = original_px[0] * 72.0 / 300.0
    expected_y_pt = original_px[1] * 72.0 / 300.0
    assert result.x0 == pytest.approx(expected_x_pt, abs=1e-6)
    assert result.y0 == pytest.approx(expected_y_pt, abs=1e-6)


def test_rotated_box_is_the_conservative_enclosing_rectangle() -> None:
    """A rotated box widens into the axis-aligned hull of its corners."""
    width, height = 2480, 3508
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), 10.0, 1.0)
    transform = PageTransform(
        dpi=300.0, affine=tuple(float(v) for v in matrix.flatten()),
        raster_width=width, raster_height=height, deskew_angle_deg=10.0,
    )

    box = BBox(1000.0, 1500.0, 1400.0, 1600.0, CoordSpace.DESKEWED_PX)
    result = transform.deskewed_to_pdf_points(box)

    # Rotating a wide, short box must make its axis-aligned hull taller.
    original_height_pt = box.height * 72.0 / 300.0
    assert result.height > original_height_pt
    assert result.area > 0


def test_singular_affine_is_rejected_loudly() -> None:
    """A degenerate transform must raise rather than emit nonsense coordinates."""
    transform = PageTransform(dpi=300.0, affine=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="singular"):
        transform.deskewed_to_pdf_points(BBox(0, 0, 10, 10, CoordSpace.DESKEWED_PX))


def test_union_refuses_to_mix_coordinate_spaces() -> None:
    """Unioning across spaces is always a bug; it must not silently succeed."""
    a = BBox(0, 0, 10, 10, CoordSpace.PDF_POINTS)
    b = BBox(0, 0, 10, 10, CoordSpace.RASTER_PX)
    with pytest.raises(ValueError, match="coordinate spaces"):
        BBox.union([a, b])


def test_union_of_empty_sequence_raises() -> None:
    with pytest.raises(ValueError):
        BBox.union([])


def test_union_covers_all_inputs() -> None:
    boxes = [
        BBox(10, 20, 30, 40, CoordSpace.PDF_POINTS),
        BBox(25, 5, 35, 60, CoordSpace.PDF_POINTS),
    ]
    result = BBox.union(boxes)
    assert (result.x0, result.y0, result.x1, result.y1) == (10, 5, 35, 60)
    assert result.space is CoordSpace.PDF_POINTS


def test_transform_survives_serialisation() -> None:
    """Transforms are persisted in JSON; the round trip must be lossless."""
    matrix = cv2.getRotationMatrix2D((1240.0, 1754.0), 2.25, 1.0)
    original = PageTransform(
        dpi=300.0, affine=tuple(float(v) for v in matrix.flatten()),
        raster_width=2480, raster_height=3508, deskew_angle_deg=2.25,
    )
    restored = PageTransform.from_dict(original.to_dict())

    box = BBox(500.0, 700.0, 900.0, 780.0, CoordSpace.DESKEWED_PX)
    assert original.deskewed_to_pdf_points(box) == restored.deskewed_to_pdf_points(box)
