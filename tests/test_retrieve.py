"""Fusion, tokenisation, and the OCR confidence gate.

These are the parts of retrieval that decide ordering without any model in the
loop, so they are testable directly and worth pinning: a bug in fusion or in
the gate changes which evidence reaches the generator, which changes every
downstream metric in the paper.
"""

from __future__ import annotations

import pytest

from core.chunk import Chunk
from core.config import Config
from core.index import tokenize
from core.retrieve import Retrieved, apply_confidence_gate, reciprocal_rank_fusion
from core.schemas import BBox, CoordSpace, Route


def _chunk(chunk_id: str, mean_conf: float) -> Chunk:
    return Chunk(
        chunk_id=chunk_id, doc_id="d", page_number=1, text="text", raw_text="text",
        bbox=BBox(0, 0, 10, 10, CoordSpace.PDF_POINTS), route=Route.OCR,
        mean_conf=mean_conf, min_conf=mean_conf, heading=None, block_ids=[0], token_count=1,
    )


def _result(row_id: int, score: float, mean_conf: float = 95.0) -> Retrieved:
    return Retrieved(chunk=_chunk(f"c{row_id}", mean_conf), row_id=row_id, score=score)


class TestTokenize:
    def test_preserves_decimal_numbers(self) -> None:
        """Splitting 40.5 into 40 and 5 is how a threshold lookup goes wrong."""
        assert "40.5" in tokenize("Severe heat wave above 40.5 degrees")

    def test_preserves_section_numbers(self) -> None:
        assert "3.2" in tokenize("See Section 3.2 for details")

    def test_is_case_insensitive(self) -> None:
        assert tokenize("Ahmedabad HEAT") == tokenize("ahmedabad heat")

    def test_drops_punctuation(self) -> None:
        assert tokenize("red-alert: 45C!") == ["red", "alert", "45c"]


class TestReciprocalRankFusion:
    def test_rewards_agreement_between_retrievers(self) -> None:
        """A document both retrievers rank highly must beat one only seen by one."""
        dense = [(1, 0.9), (2, 0.8)]
        bm25 = [(1, 5.0), (3, 4.0)]
        fused = reciprocal_rank_fusion([dense, bm25], rrf_k=60)

        assert fused[1] > fused[2]
        assert fused[1] > fused[3]

    def test_uses_rank_not_score_magnitude(self) -> None:
        """BM25's unbounded scale must not dominate cosine similarity."""
        dense = [(1, 0.99)]
        bm25 = [(2, 10_000.0)]
        fused = reciprocal_rank_fusion([dense, bm25], rrf_k=60)

        assert fused[1] == pytest.approx(fused[2])

    def test_larger_k_flattens_rank_advantage(self) -> None:
        ranked = [[(1, 1.0), (2, 0.5)]]
        tight = reciprocal_rank_fusion(ranked, rrf_k=1)
        flat = reciprocal_rank_fusion(ranked, rrf_k=1000)

        assert tight[1] / tight[2] > flat[1] / flat[2]

    def test_empty_lists_fuse_to_nothing(self) -> None:
        assert reciprocal_rank_fusion([[], []], rrf_k=60) == {}

    def test_single_list_preserves_order(self) -> None:
        fused = reciprocal_rank_fusion([[(7, 1.0), (8, 0.9), (9, 0.8)]], rrf_k=60)
        assert sorted(fused, key=lambda r: -fused[r]) == [7, 8, 9]


class TestConfidenceGate:
    def test_penalises_below_floor(self, cfg: Config) -> None:
        cfg = cfg.with_override("retrieve.confidence_gate.enabled", True)
        cfg = cfg.with_override("retrieve.confidence_gate.min_mean_conf", 65.0)
        cfg = cfg.with_override("retrieve.confidence_gate.penalty", 0.5)

        low, high = _result(0, 1.0, mean_conf=40.0), _result(1, 1.0, mean_conf=90.0)
        apply_confidence_gate([low, high], cfg)

        assert low.score == pytest.approx(0.5)
        assert low.conf_penalised
        assert high.score == pytest.approx(1.0)
        assert not high.conf_penalised

    def test_down_weights_rather_than_drops(self, cfg: Config) -> None:
        """A low-confidence chunk with an overwhelming match must still survive."""
        cfg = cfg.with_override("retrieve.confidence_gate.enabled", True)
        cfg = cfg.with_override("retrieve.confidence_gate.min_mean_conf", 65.0)
        cfg = cfg.with_override("retrieve.confidence_gate.penalty", 0.35)

        strong_low = _result(0, 10.0, mean_conf=30.0)
        weak_high = _result(1, 1.0, mean_conf=99.0)
        results = apply_confidence_gate([strong_low, weak_high], cfg)

        assert len(results) == 2
        assert strong_low.score > weak_high.score

    def test_disabled_gate_is_a_no_op(self, cfg: Config) -> None:
        cfg = cfg.with_override("retrieve.confidence_gate.enabled", False)
        low = _result(0, 1.0, mean_conf=10.0)
        apply_confidence_gate([low], cfg)

        assert low.score == pytest.approx(1.0)
        assert not low.conf_penalised

    def test_negative_scores_are_pushed_down_not_promoted(self, cfg: Config) -> None:
        """Cross-encoder logits go negative; multiplying would promote them."""
        cfg = cfg.with_override("retrieve.confidence_gate.enabled", True)
        cfg = cfg.with_override("retrieve.confidence_gate.min_mean_conf", 65.0)
        cfg = cfg.with_override("retrieve.confidence_gate.penalty", 0.5)

        negative = _result(0, -2.0, mean_conf=20.0)
        apply_confidence_gate([negative], cfg)

        assert negative.score < -2.0
