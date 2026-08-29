"""OCR correction: gating, availability, and the raw/corrected split.

The model itself is trained on Colab and its weights are not in the repo, so
these tests cover the logic around it: when a line is routed to the model, what
happens when the weights are absent, and that raw OCR survives correction so
Ablation 2 has something to compare.
"""

from __future__ import annotations

import json

import pytest

from core.chunk import chunk_page, line_text
from core.config import Config
from core.correct import (
    CorrectionStats, CorrectorUnavailable, OCRCorrector, correct_document,
    is_degenerate, model_dir, resolve_device, should_correct, weights_available,
)
from core.schemas import BBox, Block, CoordSpace, Line, Route, Word


def _line(text: str, conf: float, corrected: str | None = None) -> Line:
    words = [Word(tok, conf, BBox(10 + 30 * i, 100, 35 + 30 * i, 110, CoordSpace.PDF_POINTS), 0, 0, i)
             for i, tok in enumerate(text.split())]
    line = Line(text, words, BBox.union([w.bbox for w in words]), 0, 0)
    line.corrected_text = corrected
    return line


class _FakePage:
    def __init__(self, lines: list[Line], route: Route = Route.OCR) -> None:
        self.blocks = [Block(lines, BBox.union([ln.bbox for ln in lines]), 0, False)]
        self.page_number = 1
        self.width_pt, self.height_pt = 595.0, 842.0

        class _R:
            pass

        self.routing = _R()
        self.routing.route = route


class _FakeDoc:
    def __init__(self, pages: list[_FakePage]) -> None:
        self.doc_id = "fake"
        self.pages = pages


class _StubCorrector:
    """Uppercases input, so any change is unambiguous."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def correct_batch(self, texts):
        self.seen.extend(texts)
        return [t.upper() for t in texts]


class TestGating:
    def test_low_confidence_lines_are_corrected(self, cfg: Config) -> None:
        threshold = float(cfg.get("correct.apply_below_conf"))
        assert should_correct(threshold - 20, cfg)

    def test_high_confidence_lines_are_left_alone(self, cfg: Config) -> None:
        """A generative model asked to fix correct text is a source of errors."""
        threshold = float(cfg.get("correct.apply_below_conf"))
        assert not should_correct(threshold + 5, cfg)

    def test_threshold_is_configurable(self, cfg: Config) -> None:
        cfg = cfg.with_override("correct.apply_below_conf", 50.0)
        assert not should_correct(60.0, cfg)
        assert should_correct(40.0, cfg)


class TestAvailability:
    def test_reports_missing_weights(self, cfg: Config, tmp_path) -> None:
        cfg = cfg.with_override("correct.model_dir", str(tmp_path / "nope"))
        assert not weights_available(cfg)

    def test_rejects_a_directory_without_weights(self, cfg: Config, tmp_path) -> None:
        d = tmp_path / "ocr_corrector"
        d.mkdir()
        (d / "config.json").write_text("{}")
        cfg = cfg.with_override("correct.model_dir", str(d))
        assert not weights_available(cfg), "config.json alone is not a checkpoint"

    def test_accepts_a_complete_checkpoint(self, cfg: Config, tmp_path) -> None:
        d = tmp_path / "ocr_corrector"
        d.mkdir()
        (d / "config.json").write_text("{}")
        (d / "model.safetensors").write_bytes(b"\x00")
        cfg = cfg.with_override("correct.model_dir", str(d))
        assert weights_available(cfg)

    def test_load_fails_loudly_and_names_the_notebook(self, cfg: Config, tmp_path) -> None:
        """Never silently substitute the untrained base model."""
        cfg = cfg.with_override("correct.model_dir", str(tmp_path / "absent"))
        with pytest.raises(CorrectorUnavailable) as exc:
            OCRCorrector(cfg).load()
        message = str(exc.value)
        assert "ocr_correction_colab.ipynb" in message
        assert "correct.enabled: false" in message

    def test_device_resolution_never_asks_for_cuda(self, cfg: Config) -> None:
        assert resolve_device("auto") in ("cpu", "mps")
        assert resolve_device("cpu") == "cpu"


class TestCorrectDocument:
    def test_corrects_only_low_confidence_ocr_lines(self, cfg: Config) -> None:
        low, high = _line("severe haat wava", 55.0), _line("severe heat wave", 97.0)
        doc = _FakeDoc([_FakePage([low, high])])
        stub = _StubCorrector()

        stats = correct_document(doc, cfg, corrector=stub)

        assert stub.seen == ["severe haat wava"]
        assert low.corrected_text == "SEVERE HAAT WAVA"
        assert high.corrected_text is None
        assert stats.lines_corrected == 1
        assert stats.lines_skipped_high_conf == 1

    def test_text_layer_pages_are_never_touched(self, cfg: Config) -> None:
        line = _line("clean digital text here", 100.0)
        doc = _FakeDoc([_FakePage([line], route=Route.TEXT_LAYER)])
        stub = _StubCorrector()

        stats = correct_document(doc, cfg, corrector=stub)

        assert stub.seen == []
        assert stats.lines_seen == 0
        assert line.corrected_text is None

    def test_raw_text_survives_correction(self, cfg: Config) -> None:
        """Ablation 2 compares raw against corrected; both must exist."""
        line = _line("severe haat wava", 55.0)
        correct_document(_FakeDoc([_FakePage([line])]), cfg, corrector=_StubCorrector())

        assert line.text == "severe haat wava"
        assert line.corrected_text == "SEVERE HAAT WAVA"

    def test_disabled_stage_does_nothing(self, cfg: Config) -> None:
        cfg = cfg.with_override("correct.enabled", False)
        line = _line("severe haat wava", 55.0)
        stub = _StubCorrector()

        stats = correct_document(_FakeDoc([_FakePage([line])]), cfg, corrector=stub)

        assert stub.seen == []
        assert stats.lines_seen == 0

    def test_stats_report_the_change_rate(self, cfg: Config) -> None:
        # Long enough to clear correct.min_chars: this test is about the
        # change-rate arithmetic, not about the admission gate.
        lines = [_line("aaa bbb ccc ddd eee", 50.0), _line("fff ggg hhh iii jjj", 50.0)]
        stats = correct_document(_FakeDoc([_FakePage(lines)]), cfg, corrector=_StubCorrector())

        assert stats.lines_corrected == 2
        assert stats.lines_changed == 2
        assert stats.to_dict()["change_rate"] == 1.0

    def test_short_lines_are_rejected_and_counted_separately(self, cfg: Config) -> None:
        """A length rejection must not be reported as a confidence rejection.

        The gate in results/correction_gate_calibration.csv was chosen because
        length, not confidence, predicts whether the corrector damages a line.
        If both rejections landed in one counter, that distinction would be
        invisible in every report the counter feeds.
        """
        cfg = cfg.with_override("correct.min_chars", 15)
        short = _line("oon oe", 50.0)          # 6 chars, low confidence
        long = _line("severe haat wava today", 50.0)
        stub = _StubCorrector()

        stats = correct_document(_FakeDoc([_FakePage([short, long])]), cfg, corrector=stub)

        assert stub.seen == ["severe haat wava today"]
        assert short.corrected_text is None
        assert stats.lines_skipped_too_short == 1
        assert stats.lines_skipped_high_conf == 0
        assert stats.lines_corrected == 1


class TestChunkUsesConfiguredText:
    def _page(self) -> _FakePage:
        return _FakePage([_line("severe haat wava at 45 degrees today",
                                60.0, corrected="severe heat wave at 45 degrees today")])

    def test_line_text_prefers_correction_by_default(self) -> None:
        line = _line("haat wava", 60.0, corrected="heat wave")
        assert line_text(line) == "heat wave"
        assert line_text(line, use_corrected=False) == "haat wava"

    def test_chunking_indexes_corrected_text_by_default(self, cfg: Config) -> None:
        chunks = chunk_page("d", self._page(), cfg)
        assert "heat wave" in chunks[0].text

    def test_ablation_two_indexes_raw_text(self, cfg: Config) -> None:
        cfg = cfg.with_override("chunk.use_corrected_text", False)
        chunks = chunk_page("d", self._page(), cfg)

        assert "haat wava" in chunks[0].text
        assert "heat wave" not in chunks[0].text

    def test_raw_text_field_is_always_the_raw_ocr(self, cfg: Config) -> None:
        chunks = chunk_page("d", self._page(), cfg)
        assert "haat wava" in chunks[0].raw_text


class TestDegeneracyGuard:
    """Greedy decoding on a byte-level model loops; the guard must catch it.

    Thresholds are corpus-derived: the longest repeat-run in real raw OCR here
    is 28 characters and 99% of corrected lines sit at 3 or below, so an
    invented run of 6 is outside the observed distribution.
    """

    def test_character_run_collapse_is_rejected(self) -> None:
        assert is_degenerate("|___ 35] KERALA AND MAHE FWS", "_" * 58)

    def test_word_loop_is_rejected(self) -> None:
        assert is_degenerate("e Tow sia szcNveleil",
                             "Towards Northeast Northeast Northeast")

    def test_emptying_a_real_line_is_rejected(self) -> None:
        assert is_degenerate("u", "")

    def test_genuine_repairs_survive(self) -> None:
        assert not is_degenerate("Nati jonal Works hop", "National Workshop")
        assert not is_degenerate("Tamparature", "Temperature")

    def test_large_but_non_repetitive_change_survives(self) -> None:
        """Low similarity is not the signal; repetition is."""
        assert not is_degenerate('4.5 "S to -6.4 4G', "4.5 degC to -6.4 degC")

    def test_repetition_already_in_the_input_is_not_the_models_fault(self) -> None:
        """A dot leader in a contents table is legitimate, not a loop."""
        assert not is_degenerate("Heat Action Plan ....... 45",
                                 "Heat Action Plan ....... 45")
