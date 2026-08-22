"""Per-page routing tests: text layer vs OCR.

Routing is the first decision in the pipeline and every later stage inherits
it. A page wrongly sent to the text layer inherits somebody else's OCR errors;
a page wrongly sent to OCR wastes seconds and loses accuracy for no reason.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from core.config import Config
from core.ingest import (
    chars_per_sq_inch, decide_route, gibberish_ratio, ingest_document, is_gibberish_token,
)
from core.schemas import CoordSpace, Route

A4_WIDTH_PT, A4_HEIGHT_PT = 595.0, 842.0


# -- the two routing signals in isolation ----------------------------------

def test_char_density_scales_with_page_area() -> None:
    text = "heatwave " * 100
    density = chars_per_sq_inch(text, A4_WIDTH_PT, A4_HEIGHT_PT)
    assert density > 0
    # Halving the page area doubles the density for the same text.
    assert chars_per_sq_inch(text, A4_WIDTH_PT / 2, A4_HEIGHT_PT) == pytest.approx(density * 2)


def test_char_density_of_empty_text_is_zero() -> None:
    assert chars_per_sq_inch("", A4_WIDTH_PT, A4_HEIGHT_PT) == 0.0


def test_char_density_ignores_a_degenerate_page() -> None:
    assert chars_per_sq_inch("heatwave", 0.0, 0.0) == 0.0


@pytest.mark.parametrize(
    "token",
    ["heatwave", "temperature", "Ahmedabad", "advisory", "NDMA", "45.6", "Vulnerable"],
)
def test_real_words_are_not_flagged_as_gibberish(token: str) -> None:
    """The heuristic must not fire on ordinary corpus vocabulary."""
    assert not is_gibberish_token(token)


@pytest.mark.parametrize(
    "token",
    ["Sxvxrx", "mxxmxm", "hEaTwAvE", "tmprtr", "��heat", "###heat###"],
)
def test_encoding_damage_is_flagged_as_gibberish(token: str) -> None:
    assert is_gibberish_token(token)


def test_gibberish_ratio_of_clean_prose_is_low() -> None:
    clean = (
        "Severe heat wave conditions are declared when the maximum temperature "
        "reaches forty five degrees Celsius over the plains"
    )
    assert gibberish_ratio(clean) < 0.1


def test_gibberish_ratio_of_damaged_text_is_high() -> None:
    damaged = "Sxvxrx hxxt wxvx dxclxrxd whxn mxxmxm tmprtr rxchxs dxgrxxs"
    assert gibberish_ratio(damaged) > 0.5


def test_gibberish_ratio_of_empty_text_is_zero() -> None:
    assert gibberish_ratio("") == 0.0


# -- the routing decision --------------------------------------------------

def test_dense_clean_text_routes_to_the_text_layer(cfg: Config) -> None:
    text = "Severe heat wave declared when temperature reaches 45 degrees. " * 40
    decision = decide_route(text, A4_WIDTH_PT, A4_HEIGHT_PT, cfg)
    assert decision.route is Route.TEXT_LAYER
    assert "usable text layer" in decision.reason


def test_empty_text_layer_routes_to_ocr(cfg: Config) -> None:
    decision = decide_route("", A4_WIDTH_PT, A4_HEIGHT_PT, cfg)
    assert decision.route is Route.OCR
    assert "too sparse" in decision.reason


def test_dense_but_corrupted_text_layer_routes_to_ocr(cfg: Config) -> None:
    """The poisoned-text-layer guard: dense enough to pass, damaged enough to reject."""
    damaged = "Sxvxrx hxxt wxvx dxclxrxd whxn mxxmxm tmprtr rxchxs dxgrxxs. " * 40
    decision = decide_route(damaged, A4_WIDTH_PT, A4_HEIGHT_PT, cfg)

    assert decision.chars_per_sq_inch >= cfg["ingest.routing.min_chars_per_sq_inch"]
    assert decision.route is Route.OCR
    assert "corrupted" in decision.reason


@pytest.mark.parametrize("forced", ["text_layer", "ocr"])
def test_forced_routing_overrides_both_signals(cfg: Config, forced: str) -> None:
    forced_cfg = cfg.with_override("ingest.routing.force", forced)
    decision = decide_route("", A4_WIDTH_PT, A4_HEIGHT_PT, forced_cfg)
    assert decision.route is Route(forced)
    assert "forced" in decision.reason


def test_routing_thresholds_come_from_config(cfg: Config) -> None:
    """Raising the density bar must push a marginal page over to OCR."""
    text = "Heat wave advisory issued today for the district. " * 40
    baseline = decide_route(text, A4_WIDTH_PT, A4_HEIGHT_PT, cfg)
    strict = decide_route(
        text, A4_WIDTH_PT, A4_HEIGHT_PT,
        cfg.with_override("ingest.routing.min_chars_per_sq_inch", 10_000.0),
    )
    assert baseline.route is Route.TEXT_LAYER
    assert strict.route is Route.OCR


# -- end to end over real PDF files ---------------------------------------

def test_born_digital_pdf_uses_the_text_layer(born_digital_pdf: Path, cfg: Config) -> None:
    record = ingest_document(born_digital_pdf, cfg)

    assert record.page_count == 1
    page = record.pages[0]
    assert page.routing.route is Route.TEXT_LAYER
    assert not record.is_scanned
    assert "HEAT ACTION PLAN" in page.text
    # Text-layer words are read from the file, not guessed.
    assert all(w.conf == 100.0 for w in page.words)


def test_scanned_pdf_is_routed_to_ocr_and_read(scanned_pdf: Path, cfg: Config) -> None:
    record = ingest_document(scanned_pdf, cfg)

    page = record.pages[0]
    assert page.routing.route is Route.OCR
    assert record.is_scanned
    assert page.words, "OCR returned no words for a page that clearly has text"
    assert "HEAT" in page.text.upper()


def test_poisoned_text_layer_pdf_is_sent_to_ocr(poisoned_text_layer_pdf: Path, cfg: Config) -> None:
    record = ingest_document(poisoned_text_layer_pdf, cfg)

    page = record.pages[0]
    assert page.routing.gibberish_ratio > cfg["ingest.routing.max_gibberish_ratio"]
    assert page.routing.route is Route.OCR


def test_every_persisted_box_is_in_pdf_points(scanned_pdf: Path, cfg: Config) -> None:
    """Nothing downstream should ever have to think about raster pixels."""
    record = ingest_document(scanned_pdf, cfg)
    page = record.pages[0]

    for block in page.blocks:
        assert block.bbox.space is CoordSpace.PDF_POINTS
        for line in block.lines:
            assert line.bbox.space is CoordSpace.PDF_POINTS
            for word in line.words:
                assert word.bbox.space is CoordSpace.PDF_POINTS


def test_ocr_boxes_land_inside_the_page(scanned_pdf: Path, cfg: Config) -> None:
    """Boxes outside the page mean the transform chain is wrong."""
    record = ingest_document(scanned_pdf, cfg)
    page = record.pages[0]
    tolerance = 2.0

    for word in page.words:
        assert -tolerance <= word.bbox.x0 <= page.width_pt + tolerance
        assert -tolerance <= word.bbox.y0 <= page.height_pt + tolerance
        assert word.bbox.x1 <= page.width_pt + tolerance
        assert word.bbox.y1 <= page.height_pt + tolerance
        assert word.bbox.width > 0 and word.bbox.height > 0


def test_ocr_words_carry_real_confidence(scanned_pdf: Path, cfg: Config) -> None:
    record = ingest_document(scanned_pdf, cfg)
    confs = [w.conf for w in record.pages[0].words]

    assert confs
    assert all(0.0 <= c <= 100.0 for c in confs)
    # -1 is Tesseract's "no text here" sentinel and must never survive.
    assert all(c != -1.0 for c in confs)


def test_deskew_is_applied_and_recorded(skewed_scanned_pdf: Path, cfg: Config) -> None:
    """A page skewed by a known angle should be detected and straightened."""
    record = ingest_document(skewed_scanned_pdf, cfg)
    page = record.pages[0]

    assert page.routing.route is Route.OCR
    assert "deskew" in page.preprocess_steps
    assert page.transform is not None
    assert abs(page.transform.deskew_angle_deg) > 0.5


def test_preprocessing_can_be_disabled_for_the_ablation(scanned_pdf: Path, cfg: Config) -> None:
    record = ingest_document(scanned_pdf, cfg.with_override("preprocess.enabled", False))
    page = record.pages[0]

    assert page.preprocess_steps == []
    assert page.transform is not None
    assert page.transform.affine is None


def test_missing_pdf_fails_loudly(cfg: Config, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ingest_document(tmp_path / "does_not_exist.pdf", cfg)
