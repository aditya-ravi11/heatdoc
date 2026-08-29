"""The synthetic OCR noise generator.

The generator defines the training distribution for the correction model, so
its properties are the experiment's assumptions. Two are load-bearing and
tested here: it must be reproducible from a seed, and its realised character
error rate must match the rate it claims. An uncalibrated generator would train
the model on text noisier than the corpus it has to correct, which teaches
aggressive editing and makes the corrector damage clean input -- the exact way
this component can end up hurting the pipeline.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from train.noise_generator import (
    CHAR_CONFUSIONS, DEGREE_CORRUPTIONS, SEQUENCE_CONFUSIONS,
    ConfidenceSampler, NoiseProfile, OCRNoiseGenerator, character_error_rate,
)

SAMPLE = ("Severe Heat Wave: Maximum Temperature Departure from normal is 6.5 degrees or more. "
          "Warm Night applies when minimum temperature departure is 4.5 to 6.4 degrees.")


class TestCharacterErrorRate:
    def test_identical_strings_score_zero(self) -> None:
        assert character_error_rate("abc", "abc") == 0.0

    def test_single_substitution(self) -> None:
        assert character_error_rate("abc", "abd") == pytest.approx(1 / 3)

    def test_empty_reference(self) -> None:
        assert character_error_rate("", "") == 0.0
        assert character_error_rate("", "x") == 1.0

    def test_counts_insertions_and_deletions(self) -> None:
        assert character_error_rate("abc", "ab") == pytest.approx(1 / 3)
        assert character_error_rate("abc", "abcd") == pytest.approx(1 / 3)


class TestDeterminism:
    def test_same_seed_gives_identical_output(self) -> None:
        a = OCRNoiseGenerator(seed=42).corrupt(SAMPLE, NoiseProfile.from_confidence(70))
        b = OCRNoiseGenerator(seed=42).corrupt(SAMPLE, NoiseProfile.from_confidence(70))
        assert a == b

    def test_different_seeds_differ(self) -> None:
        a = OCRNoiseGenerator(seed=1).corrupt(SAMPLE, NoiseProfile.from_confidence(60))
        b = OCRNoiseGenerator(seed=2).corrupt(SAMPLE, NoiseProfile.from_confidence(60))
        assert a != b

    def test_a_training_set_regenerates_exactly(self) -> None:
        def build(seed: int) -> list[str]:
            g = OCRNoiseGenerator(seed=seed)
            return [g.corrupt(SAMPLE, NoiseProfile.from_confidence(75)) for _ in range(20)]

        assert build(7) == build(7)


class TestCalibration:
    """The generator must inject the error rate it advertises."""

    @pytest.mark.parametrize("conf", [90, 85, 80, 70, 60, 55, 45, 40])
    def test_measured_cer_tracks_the_target(self, conf: int) -> None:
        profile = NoiseProfile.from_confidence(conf)
        target = profile.char_error_rate / (NoiseProfile.CALIBRATION * 0.70)
        measured = float(np.mean([
            character_error_rate(SAMPLE, OCRNoiseGenerator(seed=s).corrupt(SAMPLE, profile))
            for s in range(60)
        ]))
        assert 0.75 <= measured / target <= 1.3, (
            f"conf={conf}: target {target:.3f}, measured {measured:.3f}. The generator has "
            f"drifted from its stated rate; retune NoiseProfile.CALIBRATION."
        )

    def test_noise_increases_monotonically_as_confidence_falls(self) -> None:
        rates = []
        for conf in (96, 85, 70, 55, 40):
            profile = NoiseProfile.from_confidence(conf)
            rates.append(float(np.mean([
                character_error_rate(SAMPLE, OCRNoiseGenerator(seed=s).corrupt(SAMPLE, profile))
                for s in range(40)
            ])))
        assert rates == sorted(rates), f"not monotone in confidence: {rates}"

    def test_high_confidence_text_is_nearly_untouched(self) -> None:
        """The model must see mostly-clean lines, or it learns to over-edit."""
        profile = NoiseProfile.from_confidence(96)
        measured = float(np.mean([
            character_error_rate(SAMPLE, OCRNoiseGenerator(seed=s).corrupt(SAMPLE, profile))
            for s in range(60)
        ]))
        assert measured < 0.03

    def test_profile_is_clamped_outside_the_valid_range(self) -> None:
        assert NoiseProfile.from_confidence(-50).char_error_rate <= 0.35
        assert NoiseProfile.from_confidence(500).char_error_rate < 0.02


class TestCorruptionMechanisms:
    def test_degree_sign_is_corrupted(self) -> None:
        profile = NoiseProfile(char_error_rate=0.0, drop_rate=0.0, insert_rate=0.0,
                               space_join_rate=0.0, space_split_rate=0.0,
                               edge_noise_rate=0.0, degree_rate=1.0)
        out = OCRNoiseGenerator(seed=3).corrupt("Threshold is 40°C today", profile)
        assert "°" not in out
        assert any(c in out for c in DEGREE_CORRUPTIONS)

    def test_spaces_can_be_joined(self) -> None:
        profile = NoiseProfile(char_error_rate=0.0, drop_rate=0.0, insert_rate=0.0,
                               space_join_rate=1.0, space_split_rate=0.0,
                               edge_noise_rate=0.0, degree_rate=0.0)
        out = OCRNoiseGenerator(seed=5).corrupt("fans or access", profile)
        assert out == "fansoraccess"

    def test_nothing_changes_at_zero_rates(self) -> None:
        profile = NoiseProfile(char_error_rate=0.0, drop_rate=0.0, insert_rate=0.0,
                               space_join_rate=0.0, space_split_rate=0.0,
                               edge_noise_rate=0.0, degree_rate=0.0)
        assert OCRNoiseGenerator(seed=1).corrupt(SAMPLE, profile) == SAMPLE

    def test_confusions_cover_the_failures_named_in_the_brief(self) -> None:
        assert ("rn", "m") in SEQUENCE_CONFUSIONS
        assert "O" in CHAR_CONFUSIONS["0"]
        assert "l" in CHAR_CONFUSIONS["1"]

    def test_digits_are_corruptible(self) -> None:
        """A misread digit in a threshold is the corpus's costliest error."""
        for digit in "0123456789":
            assert digit in CHAR_CONFUSIONS


class TestMakePair:
    def test_pair_keeps_the_clean_reference(self) -> None:
        pair = OCRNoiseGenerator(seed=1).make_pair(SAMPLE, NoiseProfile.from_confidence(60))
        assert pair["clean"] == SAMPLE
        assert pair["noisy"] != SAMPLE


class TestConfidenceSampler:
    def test_samples_only_observed_values(self) -> None:
        sampler = ConfidenceSampler([10.0, 50.0, 90.0])
        rng = random.Random(0)
        assert {sampler.sample(rng) for _ in range(50)} <= {10.0, 50.0, 90.0}

    def test_rejects_an_empty_distribution(self) -> None:
        with pytest.raises(ValueError):
            ConfidenceSampler([])

    def test_round_trips_through_disk(self, tmp_path) -> None:
        """Colab has no corpus, so the distribution travels as a file."""
        original = ConfidenceSampler([12.5, 44.0, 96.0])
        path = original.save(tmp_path / "conf.json")
        assert ConfidenceSampler.load(path).confidences == original.confidences

    def test_sampled_generator_produces_a_bimodal_mix(self) -> None:
        """Matching the corpus means most lines nearly clean, a minority wrecked."""
        sampler = ConfidenceSampler([96.0] * 50 + [45.0] * 50)
        generator = OCRNoiseGenerator(seed=11, sampler=sampler)
        cers = np.array([character_error_rate(SAMPLE, generator.corrupt(SAMPLE))
                         for _ in range(200)])
        assert (cers < 0.03).mean() > 0.3
        assert (cers > 0.10).mean() > 0.3
