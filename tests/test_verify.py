"""Verification: the checks that make a citation mean something.

The numeric containment test matters most. Lexical and semantic overlap both
score a fluent paraphrase highly even when it has changed a digit, and a
changed digit in a heat threshold is the difference between guidance and harm.
"""

from __future__ import annotations

import pytest

from core.chunk import Chunk
from core.config import Config
from core.generate import AbstainReason, Answer, Claim
from core.retrieve import Retrieved
from core.schemas import BBox, CoordSpace, Route
from core.verify import (
    check_numbers, content_words, degree_recovered_numbers, lexical_overlap,
    numbers_in, verify, verify_claim,
)

COASTAL = ("For coastal areas, a heat wave is declared with a maximum temperature departure "
           "of 4.5 degrees or more from normal, provided the actual maximum temperature is "
           "37 degrees Celsius or more.")


def _result(cid: str, text: str, conf: float = 95.0) -> Retrieved:
    chunk = Chunk(chunk_id=cid, doc_id="doc", page_number=3, text=text, raw_text=text,
                  bbox=BBox(10, 20, 100, 60, CoordSpace.PDF_POINTS), route=Route.OCR,
                  mean_conf=conf, min_conf=conf, heading=None, block_ids=[0],
                  token_count=len(text.split()))
    return Retrieved(chunk=chunk, row_id=1, score=5.0, corpus_similarity=0.8)


def _answer(claims: list[Claim], evidence: list[Retrieved], text: str = "answer text") -> Answer:
    return Answer(answer=text, claims=claims, citations=[], abstained=False, reason="",
                  evidence=evidence)


class TestPrimitives:
    def test_content_words_drops_stopwords(self) -> None:
        assert "the" not in content_words("the heat wave")
        assert "heat" in content_words("the heat wave")

    def test_lexical_overlap_is_containment_not_jaccard(self) -> None:
        """A short true claim inside a long chunk must score high, not be penalised."""
        assert lexical_overlap("coastal 37 degrees", COASTAL) > 0.9

    def test_numbers_normalise_decimals(self) -> None:
        assert numbers_in("40.0 and 40") == {"40"}

    def test_numbers_extracts_decimals(self) -> None:
        assert "4.5" in numbers_in("departure of 4.5 degrees")


class TestNumericContainment:
    def test_flags_a_number_absent_from_evidence(self) -> None:
        missing = check_numbers("The coastal threshold is 45 degrees.", [COASTAL])
        assert missing == ["45"]

    def test_accepts_numbers_present_in_evidence(self) -> None:
        assert check_numbers("Coastal needs 37 degrees and 4.5 departure.", [COASTAL]) == []

    def test_ignores_years(self) -> None:
        """Years usually restate the question rather than assert a threshold."""
        assert check_numbers("The 2024 framework applies.", [COASTAL]) == []

    def test_ignores_small_ordinals(self) -> None:
        assert check_numbers("There is 1 criterion.", [COASTAL]) == []


class TestVerifyClaim:
    def test_supports_a_faithful_claim(self, cfg: Config) -> None:
        verdict = verify_claim(Claim("Coastal areas need 37 degrees or more.", [1]),
                               [_result("c1", COASTAL)], cfg)
        assert verdict.supported, verdict.reason

    def test_rejects_a_claim_citing_a_nonexistent_id(self, cfg: Config) -> None:
        verdict = verify_claim(Claim("anything", [7]), [_result("c1", COASTAL)], cfg)
        assert not verdict.supported
        assert verdict.unresolved_ids == [7]

    def test_rejects_a_fluent_paraphrase_with_a_changed_number(self, cfg: Config) -> None:
        """The failure overlap checks alone cannot catch."""
        claim = Claim("For coastal areas a heat wave is declared when the maximum temperature "
                      "is 45 degrees Celsius or more.", [1])
        verdict = verify_claim(claim, [_result("c1", COASTAL)], cfg)

        assert not verdict.supported
        assert "45" in verdict.missing_numbers
        assert verdict.lexical_overlap > 0.5, "and it would have passed on overlap alone"

    def test_rejects_an_unrelated_claim(self, cfg: Config) -> None:
        verdict = verify_claim(Claim("Delhi runs a cool roof programme for slum housing.", [1]),
                               [_result("c1", COASTAL)], cfg)
        assert not verdict.supported


class TestVerifyAnswer:
    def test_passes_a_fully_supported_answer(self, cfg: Config) -> None:
        answer = _answer([Claim("Coastal areas need 37 degrees or more.", [1])],
                         [_result("c1", COASTAL)])
        out = verify(answer, cfg)

        assert not out.abstained
        assert out.verification["action"] == "passed"
        assert out.verification["claims_supported"] == 1

    def test_strips_an_unsupported_claim(self, cfg: Config) -> None:
        cfg = cfg.with_override("verify.on_unsupported_claim", "strip")
        answer = _answer(
            [Claim("Coastal areas need 37 degrees or more.", [1]),
             Claim("The threshold in Ahmedabad is 45 degrees.", [1])],
            [_result("c1", COASTAL)],
        )
        out = verify(answer, cfg)

        assert not out.abstained
        assert out.verification["action"] == "stripped"
        assert len(out.claims) == 1
        assert "37" in out.claims[0].text

    def test_abstains_when_policy_says_so(self, cfg: Config) -> None:
        cfg = cfg.with_override("verify.on_unsupported_claim", "abstain")
        answer = _answer([Claim("The threshold is 45 degrees.", [1])], [_result("c1", COASTAL)])
        out = verify(answer, cfg)

        assert out.abstained
        assert out.abstain_reason is AbstainReason.VERIFICATION_FAILED

    def test_abstains_when_stripping_leaves_too_few_claims(self, cfg: Config) -> None:
        cfg = cfg.with_override("verify.on_unsupported_claim", "strip")
        cfg = cfg.with_override("verify.min_supported_claims", 1)
        answer = _answer([Claim("The threshold is 45 degrees.", [1])], [_result("c1", COASTAL)])
        out = verify(answer, cfg)

        assert out.abstained
        assert out.verification["action"] == "abstained_after_stripping"

    def test_disabled_verification_passes_through_and_says_so(self, cfg: Config) -> None:
        """Ablation 5 must be distinguishable from 'verification passed'."""
        cfg = cfg.with_override("verify.enabled", False)
        answer = _answer([Claim("The threshold is 45 degrees.", [1])], [_result("c1", COASTAL)])
        out = verify(answer, cfg)

        assert not out.abstained
        assert out.verification["enabled"] is False
        assert len(out.claims) == 1, "nothing is stripped when verification is off"

    def test_an_existing_abstention_is_left_alone(self, cfg: Config) -> None:
        answer = Answer(answer="", claims=[], citations=[], abstained=True, reason="weak",
                        abstain_reason=AbstainReason.WEAK_RETRIEVAL, evidence=[])
        out = verify(answer, cfg)

        assert out.abstained
        assert out.abstain_reason is AbstainReason.WEAK_RETRIEVAL

    def test_citations_are_recomputed_after_stripping(self, cfg: Config) -> None:
        """A stripped claim must not leave its citation behind."""
        cfg = cfg.with_override("verify.on_unsupported_claim", "strip")
        evidence = [_result("c1", COASTAL), _result("c2", "Unrelated text about drainage.")]
        answer = _answer(
            [Claim("Coastal areas need 37 degrees or more.", [1]),
             Claim("The threshold is 45 degrees.", [2])],
            evidence,
        )
        out = verify(answer, cfg)

        assert [c.evidence_id for c in out.citations] == [1]


class TestDegreeSignRecovery:
    """A lost degree sign merges a temperature with its unit: 37 C -> "370 C".

    Measured on the corpus: one Surat page yields 370, 520, 410, 510, 330, 400,
    270, 320 and 430 -- every one a temperature whose sign was dropped by PDF
    text extraction. Without recovery, numeric containment rejected a correct
    answer citing 37 C because the evidence appeared to contain 370.
    """

    SURAT = ("Heat wave may be described when maximum temp. departure is >4.50C from "
             "normal and or provided maximum temperature \u2265 370 C")

    def test_recovers_a_merged_temperature(self) -> None:
        assert "37" in degree_recovered_numbers(self.SURAT)

    def test_keeps_the_literal_reading_too(self) -> None:
        """Recovery adds a candidate; it never removes one."""
        assert "370" in degree_recovered_numbers(self.SURAT)

    def test_does_not_rewrite_a_genuine_two_digit_temperature(self) -> None:
        """A real "40C" must not become 4."""
        recovered = degree_recovered_numbers("heat wave declared at 40C in the plains")
        assert "40" in recovered
        assert "4" not in recovered

    def test_only_applies_before_a_unit(self) -> None:
        """A bare 370 with no C is a number, not a merged temperature."""
        assert "37" not in degree_recovered_numbers("a total of 370 stations reported")

    def test_correct_claim_is_no_longer_rejected(self) -> None:
        assert check_numbers("departure of 4.5 degrees with maximum temperature 37 C",
                             [self.SURAT]) == []

    def test_a_fabricated_number_is_still_caught(self) -> None:
        """Recovery must not become a blanket amnesty."""
        assert check_numbers("the threshold is 45 degrees", [self.SURAT]) == ["45"]

    def test_recovery_requires_a_round_hundred(self) -> None:
        """375 C is not a merged 37.5; only trailing-zero values are recovered."""
        assert "37.5" not in degree_recovered_numbers("maximum temperature 375 C")
