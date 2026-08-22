"""Chunk metadata integrity.

A chunk is the unit a citation resolves to, so the metadata it carries is not
decoration: if a chunk's bbox is in the wrong space, or its page number is
wrong, or its confidence does not reflect the words it actually contains, the
system will cite confidently and point at nothing. These tests pin the
invariants that the citation contract rests on.
"""

from __future__ import annotations

import pytest

from core.chunk import (
    Chunk, chunk_document, chunk_page, coalesce_runts, count_tokens,
    is_meaningful, looks_like_heading,
)
from core.config import Config
from core.ingest import ingest_document
from core.schemas import BBox, Block, CoordSpace, Line, Route, Word


def _word(text: str, conf: float, x0: float, y0: float, x1: float, y1: float,
          block_id: int = 0, line_id: int = 0, word_id: int = 0) -> Word:
    return Word(text, conf, BBox(x0, y0, x1, y1, CoordSpace.PDF_POINTS), block_id, line_id, word_id)


def _line(text: str, confs: list[float], y: float, block_id: int = 0, line_id: int = 0) -> Line:
    words = [
        _word(tok, conf, 10.0 + 30 * i, y, 35.0 + 30 * i, y + 10, block_id, line_id, i)
        for i, (tok, conf) in enumerate(zip(text.split(), confs))
    ]
    return Line(text, words, BBox.union([w.bbox for w in words]), block_id, line_id)


def _block(lines: list[Line], block_id: int = 0, is_heading: bool = False) -> Block:
    return Block(lines, BBox.union([ln.bbox for ln in lines]), block_id, is_heading)


class _FakePage:
    """Minimal stand-in for PageRecord, so chunk tests need no PDF."""

    def __init__(self, blocks: list[Block], page_number: int = 1, route: Route = Route.OCR) -> None:
        self.blocks = blocks
        self.page_number = page_number
        self.width_pt, self.height_pt = 595.0, 842.0

        class _R:
            pass

        self.routing = _R()
        self.routing.route = route


def test_chunk_ids_are_unique_and_encode_page(cfg: Config) -> None:
    blocks = [_block([_line(f"body text number {i} here", [95.0] * 5, 100.0 + 20 * i, i)], i)
              for i in range(6)]
    chunks = chunk_page("docx", _FakePage(blocks, page_number=7), cfg)

    assert chunks, "expected at least one chunk"
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    for c in chunks:
        assert c.page_number == 7
        assert c.chunk_id.startswith("docx:p7:c")


def test_chunk_bbox_is_pdf_points_and_contains_its_words(cfg: Config) -> None:
    """The union box must be in PDF points and enclose every source word."""
    lines = [_line("severe heat wave at 45 degrees", [90.0] * 6, 100.0, 0, i) for i in range(3)]
    chunks = chunk_page("d", _FakePage([_block(lines)]), cfg)

    assert len(chunks) == 1
    box = chunks[0].bbox
    assert box.space is CoordSpace.PDF_POINTS
    for line in lines:
        for w in line.words:
            assert box.x0 <= w.bbox.x0 and w.bbox.x1 <= box.x1
            assert box.y0 <= w.bbox.y0 and w.bbox.y1 <= box.y1


def test_confidence_is_aggregated_from_actual_words(cfg: Config) -> None:
    """min_conf must expose the worst word, not be smoothed away by the mean."""
    line = _line("threshold is 40 degrees celsius", [99.0, 99.0, 12.0, 99.0, 99.0], 100.0)
    chunks = chunk_page("d", _FakePage([_block([line])]), cfg)

    assert len(chunks) == 1
    assert chunks[0].min_conf == pytest.approx(12.0)
    assert chunks[0].mean_conf == pytest.approx((99 + 99 + 12 + 99 + 99) / 5)


def test_route_is_carried_from_the_page(cfg: Config) -> None:
    block = _block([_line("some ordinary body text here", [88.0] * 5, 100.0)])
    ocr = chunk_page("d", _FakePage([block], route=Route.OCR), cfg)
    digital = chunk_page("d", _FakePage([block], route=Route.TEXT_LAYER), cfg)

    assert ocr[0].route is Route.OCR
    assert digital[0].route is Route.TEXT_LAYER


def test_heading_is_attached_to_following_chunk(cfg: Config) -> None:
    heading = _block([_line("3.2 Key Strategies", [95.0] * 3, 90.0, 0)], 0)
    body = _block([_line("cool roofs and shaded bus shelters are recommended",
                         [95.0] * 8, 110.0, 1)], 1)
    chunks = chunk_page("d", _FakePage([heading, body]), cfg)

    assert len(chunks) == 1
    assert chunks[0].heading == "3.2 Key Strategies"
    assert "Key Strategies" in chunks[0].text


def test_chunks_never_span_pages(cfg: Config) -> None:
    """One chunk, one page: the citation viewer renders exactly one page image."""
    blocks = [_block([_line("text on the page for testing", [95.0] * 6, 100.0)])]
    page1 = chunk_page("d", _FakePage(blocks, page_number=1), cfg, start_ordinal=0)
    page2 = chunk_page("d", _FakePage(blocks, page_number=2), cfg, start_ordinal=len(page1))

    assert {c.page_number for c in page1} == {1}
    assert {c.page_number for c in page2} == {2}
    assert not ({c.chunk_id for c in page1} & {c.chunk_id for c in page2})


def test_oversized_block_is_split_below_max_tokens(cfg: Config) -> None:
    max_tokens = int(cfg.get("chunk.max_tokens"))
    lines = [_line(" ".join(f"word{j}" for j in range(20)), [95.0] * 20, 100.0 + 12 * i, 0, i)
             for i in range(60)]
    chunks = chunk_page("d", _FakePage([_block(lines)]), cfg)

    assert len(chunks) > 1
    assert all(c.token_count <= max_tokens for c in chunks)


def test_raw_text_is_preserved_alongside_correction(cfg: Config) -> None:
    """Stage 4 rewrites text; the raw OCR must survive for the CER ablation."""
    line = _line("severe heat wave at 4S degrees", [70.0] * 6, 100.0)
    line.corrected_text = "severe heat wave at 45 degrees"
    chunks = chunk_page("d", _FakePage([_block([line])]), cfg)

    assert "45 degrees" in chunks[0].text
    assert "4S degrees" in chunks[0].raw_text


class TestMeaningfulness:
    """Page furniture must not reach the index."""

    def _chunk(self, text: str) -> Chunk:
        return Chunk(
            chunk_id="d:p1:c0", doc_id="d", page_number=1, text=text, raw_text=text,
            bbox=BBox(0, 0, 10, 10, CoordSpace.PDF_POINTS), route=Route.OCR,
            mean_conf=90.0, min_conf=90.0, heading=None, block_ids=[0],
            token_count=count_tokens(text),
        )

    @pytest.mark.parametrize("junk", ["4", "12", "- - -", "|", "iii"])
    def test_rejects_page_furniture(self, junk: str) -> None:
        assert not is_meaningful(self._chunk(junk))

    @pytest.mark.parametrize("real", [
        "Red alert: 45 degrees and above",
        "Yellow alert 40 C to 42 C",
        "Drink water frequently",
    ])
    def test_keeps_short_but_citable_content(self, real: str) -> None:
        assert is_meaningful(self._chunk(real))


class TestCoalescing:
    def _chunk(self, ordinal: int, tokens: int, page: int = 1) -> Chunk:
        text = " ".join(["word"] * tokens)
        return Chunk(
            chunk_id=f"d:p{page}:c{ordinal}", doc_id="d", page_number=page, text=text,
            raw_text=text, bbox=BBox(0, 0, 10, 10, CoordSpace.PDF_POINTS), route=Route.OCR,
            mean_conf=90.0, min_conf=80.0, heading=None, block_ids=[ordinal], token_count=tokens,
        )

    def test_merges_adjacent_runts(self) -> None:
        merged = coalesce_runts([self._chunk(0, 30), self._chunk(1, 40)],
                                min_tokens=120, max_tokens=500)
        assert len(merged) == 1
        assert merged[0].token_count == 70

    def test_never_exceeds_max_tokens(self) -> None:
        merged = coalesce_runts([self._chunk(0, 400), self._chunk(1, 300)],
                                min_tokens=120, max_tokens=500)
        assert len(merged) == 2

    def test_never_merges_across_pages(self) -> None:
        merged = coalesce_runts([self._chunk(0, 30, page=1), self._chunk(1, 30, page=2)],
                                min_tokens=120, max_tokens=500)
        assert len(merged) == 2
        assert [c.page_number for c in merged] == [1, 2]

    def test_merged_bbox_covers_both_sources(self) -> None:
        a, b = self._chunk(0, 30), self._chunk(1, 30)
        object.__setattr__(a, "bbox", BBox(10, 10, 20, 20, CoordSpace.PDF_POINTS))
        object.__setattr__(b, "bbox", BBox(50, 60, 70, 80, CoordSpace.PDF_POINTS))
        merged = coalesce_runts([a, b], min_tokens=120, max_tokens=500)
        assert (merged[0].bbox.x0, merged[0].bbox.y0) == (10, 10)
        assert (merged[0].bbox.x1, merged[0].bbox.y1) == (70, 80)

    def test_merged_min_conf_takes_the_worse_value(self) -> None:
        a, b = self._chunk(0, 30), self._chunk(1, 30)
        b.min_conf = 21.0
        merged = coalesce_runts([a, b], min_tokens=120, max_tokens=500)
        assert merged[0].min_conf == pytest.approx(21.0)


class TestHeadingDetection:
    @pytest.mark.parametrize("text", [
        "3.2 Key Strategies", "HEAT ACTION PLAN", "Early Warning and Communications",
    ])
    def test_detects_headings(self, text: str, cfg: Config) -> None:
        assert looks_like_heading(_block([_line(text, [95.0] * len(text.split()), 100.0)]), cfg)

    @pytest.mark.parametrize("text", [
        "the district collector shall convene a review meeting before the season begins.",
    ])
    def test_rejects_body_text(self, text: str, cfg: Config) -> None:
        assert not looks_like_heading(_block([_line(text, [95.0] * len(text.split()), 100.0)]), cfg)


def test_end_to_end_chunk_metadata_on_a_real_pdf(scanned_pdf, cfg: Config) -> None:
    """Every field the citation contract needs is populated from a real scan."""
    doc = ingest_document(scanned_pdf, cfg, doc_id="fixture_scan")
    chunks = chunk_document(doc, cfg)

    assert chunks, "a scanned fixture page should yield at least one chunk"
    pages = {p.page_number for p in doc.pages}
    for c in chunks:
        assert c.doc_id == "fixture_scan"
        assert c.page_number in pages
        assert c.bbox.space is CoordSpace.PDF_POINTS
        assert c.bbox.area > 0
        assert 0.0 <= c.min_conf <= c.mean_conf <= 100.0
        assert c.token_count == count_tokens(c.text)
        assert c.text.strip()
