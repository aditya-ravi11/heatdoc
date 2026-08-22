"""Persistence tests: serialisation fidelity and resumability.

The processed JSON is the boundary between ingestion and everything downstream,
so a lossy round trip here would corrupt citations without any stage raising an
error.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from core.config import Config
from core.ingest import content_hash, ingest_document
from core.schemas import CoordSpace, DocRecord
from core.store import is_up_to_date, list_doc_ids, load_doc, processed_path, save_doc


@pytest.fixture
def local_cfg(cfg: Config, tmp_path: Path) -> Config:
    """Config pointed at a throwaway processed directory."""
    return cfg.with_override("paths.processed", str(tmp_path / "processed"))


def test_round_trip_preserves_every_word(scanned_pdf: Path, local_cfg: Config) -> None:
    original = ingest_document(scanned_pdf, local_cfg)
    save_doc(original, local_cfg)
    restored = load_doc(local_cfg, original.doc_id)

    assert restored is not None
    assert restored.doc_id == original.doc_id
    assert restored.page_count == original.page_count

    original_words = original.pages[0].words
    restored_words = restored.pages[0].words
    assert len(restored_words) == len(original_words)
    for before, after in zip(original_words, restored_words):
        assert after.text == before.text
        assert after.conf == before.conf
        assert after.bbox == before.bbox
        assert after.bbox.space is CoordSpace.PDF_POINTS


def test_round_trip_preserves_the_page_transform(skewed_scanned_pdf: Path, local_cfg: Config) -> None:
    """Losing the transform would make every stored box unmappable."""
    original = ingest_document(skewed_scanned_pdf, local_cfg)
    save_doc(original, local_cfg)
    restored = load_doc(local_cfg, original.doc_id)

    before = original.pages[0].transform
    after = restored.pages[0].transform
    assert after is not None and before is not None
    assert after.affine == before.affine
    assert after.dpi == before.dpi
    assert after.deskew_angle_deg == pytest.approx(before.deskew_angle_deg)


def test_round_trip_preserves_routing_provenance(born_digital_pdf: Path, local_cfg: Config) -> None:
    original = ingest_document(born_digital_pdf, local_cfg)
    save_doc(original, local_cfg)
    restored = load_doc(local_cfg, original.doc_id)

    assert restored.pages[0].routing.route is original.pages[0].routing.route
    assert restored.pages[0].routing.reason == original.pages[0].routing.reason
    assert restored.pages[0].routing.chars_per_sq_inch == pytest.approx(
        original.pages[0].routing.chars_per_sq_inch
    )


def test_unchanged_document_is_reported_up_to_date(scanned_pdf: Path, local_cfg: Config) -> None:
    record = ingest_document(scanned_pdf, local_cfg)
    save_doc(record, local_cfg)

    assert is_up_to_date(local_cfg, record.doc_id, content_hash(scanned_pdf), record.config_hash)


def test_changed_ingest_config_invalidates_the_cache(scanned_pdf: Path, local_cfg: Config) -> None:
    """Re-running under a different preprocessing setting must redo the work."""
    record = ingest_document(scanned_pdf, local_cfg)
    save_doc(record, local_cfg)

    changed = local_cfg.with_override("preprocess.denoise.enabled", False)
    assert not is_up_to_date(
        local_cfg, record.doc_id, content_hash(scanned_pdf),
        changed.subtree_hash("ingest", "preprocess", "ocr"),
    )


def test_unrelated_config_change_keeps_the_cache_valid(scanned_pdf: Path, local_cfg: Config) -> None:
    """Changing a retrieval knob must not force the whole corpus to be re-OCRed."""
    record = ingest_document(scanned_pdf, local_cfg)
    save_doc(record, local_cfg)

    changed = local_cfg.with_override("retrieve.top_k", 99)
    assert is_up_to_date(
        local_cfg, record.doc_id, content_hash(scanned_pdf),
        changed.subtree_hash("ingest", "preprocess", "ocr"),
    )


def test_missing_document_is_not_up_to_date(local_cfg: Config) -> None:
    assert not is_up_to_date(local_cfg, "never_ingested", "abc123", "def456")
    assert load_doc(local_cfg, "never_ingested") is None


def test_corrupt_processed_file_is_reported_rather_than_raising(local_cfg: Config) -> None:
    """A half-written JSON must trigger re-ingestion, not crash the run."""
    path = processed_path(local_cfg, "corrupt_doc")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"doc_id": "corrupt_doc", "pages": [truncated')

    assert load_doc(local_cfg, "corrupt_doc") is None
    assert not is_up_to_date(local_cfg, "corrupt_doc", "abc", "def")


def test_save_is_atomic_and_leaves_no_temp_file(scanned_pdf: Path, local_cfg: Config) -> None:
    record = ingest_document(scanned_pdf, local_cfg)
    path = save_doc(record, local_cfg)

    assert path.exists()
    assert not path.with_suffix(".json.tmp").exists()
    assert list_doc_ids(local_cfg) == [record.doc_id]


def test_scanned_flag_reflects_measured_routing(scanned_pdf: Path, born_digital_pdf: Path, local_cfg: Config) -> None:
    """The manifest's scanned flag is measured from routing, not asserted."""
    scanned = ingest_document(scanned_pdf, local_cfg)
    digital = ingest_document(born_digital_pdf, local_cfg)

    assert scanned.is_scanned and scanned.ocr_page_count == scanned.page_count
    assert not digital.is_scanned and digital.ocr_page_count == 0


def test_empty_document_is_not_marked_scanned() -> None:
    """Guards the ``page_count > 0`` term in the is_scanned property."""
    empty = DocRecord(
        doc_id="empty", title="Empty", source_path="/tmp/empty.pdf",
        pages=[], content_hash="x", config_hash="y",
    )
    assert not empty.is_scanned
