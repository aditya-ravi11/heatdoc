"""Synthetic OCR noise, modelled on this corpus's real Tesseract failures.

Training data for the correction model is built by taking clean text from the
born-digital documents and corrupting it. The corruption is not invented: every
substitution class below was read off actual low-confidence lines in
``data/processed/``. Representative observed errors, with the clean form on the
right:

    Maxamum Tamporature      -> Maximum Temperature      (vowel confusion)
    Whan minum lemparntuce   -> When minimum temperature (vowel + t/l + r/n)
    Departum from nornot     -> Departure from normal
    Sevore Cycianic Storm    -> Severe Cyclonic Storm    (e/o, l/i)
    Wind spood / apeod       -> Wind speed               (e/o, s/a)
    Severe Hest Wave         -> Severe Heat Wave         (a/s)
    Move to coal place       -> Move to cool place
    workers atter work       -> workers after work       (f/t)
    fanoraccess              -> fans or access           (space collapse)
    4.5 "S to -6.4 4G        -> 4.5 C to -6.4 C          (degree sign)
    (no soft drinks}         -> (no soft drinks)
    88-117 kimph             -> 88-117 kmph              (inserted char)

Two properties matter for the experiment to be meaningful:

**Noise rate is sampled from the measured confidence distribution.** Word
confidences across the 50,003 OCR words in this corpus are strongly bimodal
(p25 = 49, p50 = 93). Corrupting every line at a uniform rate would train the
model on a world that does not exist here -- most lines are nearly clean and a
minority are badly damaged, so the model must learn to leave good text alone.

**The generator is not the evaluator.** A corrector trained on this and scored
against text corrupted by this same function measures whether it can invert one
Python function. That is why the real held-out set of hand-transcribed pages is
the only source of a headline CER/WER number, and why anything measured against
synthetic noise is tagged ``synthetic_holdout`` wherever it is reported.
"""

from __future__ import annotations

import json
import random
import re
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

# Character-level confusions observed in this corpus. Each maps a clean
# character to the characters Tesseract actually produced in its place.
CHAR_CONFUSIONS: dict[str, tuple[str, ...]] = {
    # Vowel confusions dominate the observed errors.
    "e": ("a", "o", "c"),
    "a": ("e", "o", "s"),
    "o": ("e", "a", "c", "0"),
    "i": ("a", "l", "1", "t"),
    "u": ("v", "n", "o"),
    # Consonant shape confusions.
    "l": ("i", "t", "1", "I"),
    "t": ("l", "f", "i", "+"),
    "f": ("t", "r"),
    "r": ("n", "c", "t"),
    "n": ("r", "m", "h", "u"),
    "m": ("n", "rn"),
    "c": ("e", "o", "("),
    "d": ("cl", "a", "o"),
    "h": ("b", "n", "li"),
    "b": ("h", "6", "l)"),
    "s": ("a", "5", "8"),
    "g": ("q", "9", "y"),
    "y": ("v", "g"),
    "v": ("y", "u", "w"),
    "w": ("vv", "v"),
    "p": ("o", "n"),
    "k": ("lc", "h"),
    # Digit and capital confusions -- these are the dangerous ones in a
    # threshold table, so they are represented deliberately.
    "0": ("O", "o", "8", "6"),
    "1": ("l", "I", "7", "i"),
    "2": ("Z", "z", "7"),
    "3": ("8", "9"),
    "4": ("A", "1", "9"),
    "5": ("S", "s", "6"),
    "6": ("G", "5", "8", "b"),
    "7": ("1", "T", "?"),
    "8": ("B", "3", "6", "0"),
    "9": ("g", "4", "3"),
    "O": ("0", "Q", "D"),
    "I": ("1", "l", "|"),
    "S": ("5", "$", "8"),
    "B": ("8", "3", "R"),
    "D": ("O", "0", "P"),
    "G": ("6", "C"),
    "C": ("G", "O", "("),
    "E": ("F", "B"),
    "T": ("7", "I"),
    "Z": ("2", "7"),
}

# Multi-character substitutions. "rn" -> "m" is the canonical OCR failure and
# appears in the brief by name.
SEQUENCE_CONFUSIONS: tuple[tuple[str, str], ...] = (
    ("rn", "m"), ("m", "rn"), ("cl", "d"), ("d", "cl"),
    ("vv", "w"), ("w", "vv"), ("ii", "u"), ("li", "h"), ("fi", "h"),
    ("tt", "ft"), ("ll", "ii"),
)

# The degree sign is read as almost anything. Getting this wrong turns a
# temperature threshold into nonsense, which is precisely the corpus's most
# safety-relevant content.
DEGREE_CORRUPTIONS: tuple[str, ...] = ('"', "©", "o", "0", "*", "^", "'", " ", "@")

# Stray marks Tesseract emits at line edges from rules, bullets and scan borders.
EDGE_NOISE: tuple[str, ...] = ("©", "@", "¢", "*", ">", "|", "~", "-", "—", "=", "e", "a", ".")

PUNCT_CONFUSIONS: dict[str, tuple[str, ...]] = {
    ")": ("}", "]", "|", ">"),
    "(": ("{", "[", "|", "<"),
    ".": (",", ";", " "),
    ",": (".", "'", ";"),
    ":": (";", "."),
    ";": (":", ","),
    "-": ("—", "~", "_", "="),
    "/": ("|", "\\", "1"),
}


@dataclass
class NoiseProfile:
    """How aggressively to corrupt one line.

    Attributes:
        char_error_rate: Probability that any given character is corrupted.
        space_join_rate: Probability of deleting a space, producing
            ``fanoraccess`` from ``fans or access``.
        space_split_rate: Probability of inserting a space inside a word.
        degree_rate: Probability of corrupting a degree sign when present.
        edge_noise_rate: Probability of prepending or appending a stray mark.
        drop_rate: Probability of deleting a character outright.
        insert_rate: Probability of duplicating or inserting a character.
    """

    #: Scales the nominal budget so measured CER lands on target. Fitted
    #: empirically against :func:`character_error_rate` over the corpus's
    #: confidence distribution; see tests/test_noise_generator.py, which fails
    #: if the generator drifts away from its own stated rates.
    CALIBRATION: float = 0.95

    char_error_rate: float = 0.06
    space_join_rate: float = 0.01
    space_split_rate: float = 0.01
    degree_rate: float = 0.35
    edge_noise_rate: float = 0.05
    drop_rate: float = 0.02
    insert_rate: float = 0.015

    @classmethod
    def from_confidence(cls, conf: float) -> "NoiseProfile":
        """Build a profile for a line Tesseract would report at ``conf``.

        The mapping is a modelling assumption, not a measurement: without
        per-line ground truth we cannot fit confidence to true character error
        rate on this corpus. It is monotone, pinned at three points chosen to
        match the visible damage in the sampled bands -- ~1% at conf 96 (the
        modal clean value), ~8% at conf 70, ~18% at conf 50 -- and linear
        between them. What is measured, and what actually matters, is the
        *distribution* of confidences the rates are drawn from.
        """
        conf = max(0.0, min(100.0, conf))
        if conf >= 96.0:
            target = 0.01
        elif conf >= 70.0:
            target = 0.01 + (96.0 - conf) / (96.0 - 70.0) * (0.08 - 0.01)
        elif conf >= 50.0:
            target = 0.08 + (70.0 - conf) / (70.0 - 50.0) * (0.18 - 0.08)
        else:
            target = min(0.35, 0.18 + (50.0 - conf) / 50.0 * 0.17)

        # The target is a budget shared across mechanisms, not a per-mechanism
        # rate. Substitution, deletion and insertion are drawn from one roll per
        # character (see _corrupt_characters) so they cannot stack, and the
        # remaining mechanisms are scaled to fit inside CALIBRATION. Without
        # this the measured CER overshot the target by 1.6-1.9x, which would
        # train the model on text noisier than the corpus it has to correct --
        # teaching it to make aggressive edits that damage clean input.
        budget = target * cls.CALIBRATION
        return cls(
            char_error_rate=budget * 0.70,
            drop_rate=budget * 0.15,
            insert_rate=budget * 0.15,
            space_join_rate=min(0.05, budget * 0.10),
            space_split_rate=min(0.05, budget * 0.10),
            degree_rate=min(0.9, target * 5.0),
            edge_noise_rate=min(0.35, target * 1.5),
        )


class ConfidenceSampler:
    """Draws line confidences from the corpus's measured distribution.

    Built from ``data/processed/`` and exported to JSON so the Colab notebook,
    which has no access to the corpus, samples from the same empirical
    distribution the laptop measured.
    """

    def __init__(self, confidences: Sequence[float]) -> None:
        if not confidences:
            raise ValueError("ConfidenceSampler needs at least one observed confidence")
        self.confidences = list(confidences)

    @classmethod
    def from_processed(cls, processed_dir: str | Path) -> "ConfidenceSampler":
        """Collect per-line mean confidence from every OCR page on disk."""
        import numpy as np

        values: list[float] = []
        for path in sorted(Path(processed_dir).glob("*.json")):
            doc = json.loads(path.read_text())
            for page in doc.get("pages", []):
                if page.get("routing", {}).get("route") != "ocr":
                    continue
                for block in page.get("blocks", []):
                    for line in block.get("lines", []):
                        words = line.get("words", [])
                        if words:
                            values.append(float(np.mean([w["conf"] for w in words])))
        if not values:
            raise ValueError(f"no OCR lines found under {processed_dir}")
        return cls(values)

    @classmethod
    def load(cls, path: str | Path) -> "ConfidenceSampler":
        """Read a saved distribution from disk."""
        return cls(json.loads(Path(path).read_text())["confidences"])

    def save(self, path: str | Path) -> Path:
        """Write the distribution to disk for use on Colab."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"confidences": self.confidences,
                                 "count": len(self.confidences)}))
        return p

    def sample(self, rng: random.Random) -> float:
        """Draw one observed confidence value."""
        return rng.choice(self.confidences)


class OCRNoiseGenerator:
    """Applies corpus-grounded OCR noise to clean text.

    Deterministic for a given seed, so a training set can be regenerated
    exactly.
    """

    def __init__(self, seed: int = 42, sampler: ConfidenceSampler | None = None) -> None:
        self.rng = random.Random(seed)
        self.sampler = sampler

    def corrupt(self, text: str, profile: NoiseProfile | None = None) -> str:
        """Corrupt one line of clean text.

        Args:
            profile: Explicit noise settings. When omitted, a confidence is
                drawn from the sampler (if one was supplied) and converted to a
                profile, so the training set inherits the corpus's real mix of
                nearly-clean and badly-damaged lines.
        """
        if profile is None:
            if self.sampler is not None:
                profile = NoiseProfile.from_confidence(self.sampler.sample(self.rng))
            else:
                profile = NoiseProfile()

        out = self._corrupt_degrees(text, profile)
        out = self._corrupt_sequences(out, profile)
        out = self._corrupt_characters(out, profile)
        out = self._corrupt_spaces(out, profile)
        out = self._add_edge_noise(out, profile)
        return out

    def _corrupt_degrees(self, text: str, profile: NoiseProfile) -> str:
        chars = []
        for ch in text:
            if ch == "°" and self.rng.random() < profile.degree_rate:
                chars.append(self.rng.choice(DEGREE_CORRUPTIONS))
            else:
                chars.append(ch)
        return "".join(chars)

    def _corrupt_sequences(self, text: str, profile: NoiseProfile) -> str:
        # One sequence substitution per line at most: these are conspicuous,
        # and stacking them produces text no OCR engine would ever emit.
        if self.rng.random() >= profile.char_error_rate * 3:
            return text
        candidates = [(src, dst) for src, dst in SEQUENCE_CONFUSIONS if src in text]
        if not candidates:
            return text
        src, dst = self.rng.choice(candidates)
        occurrences = [m.start() for m in re.finditer(re.escape(src), text)]
        at = self.rng.choice(occurrences)
        return text[:at] + dst + text[at + len(src):]

    def _corrupt_characters(self, text: str, profile: NoiseProfile) -> str:
        out: list[str] = []
        drop_to = profile.drop_rate
        insert_to = drop_to + profile.insert_rate
        substitute_to = insert_to + profile.char_error_rate
        for ch in text:
            # Exactly one mutation decision per character. Drawing separately
            # for deletion and substitution lets both fire on the same
            # character and inflates the realised error rate above the budget.
            roll = self.rng.random()
            if roll < drop_to and not ch.isspace():
                continue
            if roll < insert_to:
                out.append(ch)
                out.append(ch if ch.isalnum() else self.rng.choice(string.ascii_lowercase))
                continue
            if roll < substitute_to:
                if ch in CHAR_CONFUSIONS:
                    out.append(self.rng.choice(CHAR_CONFUSIONS[ch]))
                    continue
                if ch in PUNCT_CONFUSIONS:
                    out.append(self.rng.choice(PUNCT_CONFUSIONS[ch]))
                    continue
            out.append(ch)
        return "".join(out)

    def _corrupt_spaces(self, text: str, profile: NoiseProfile) -> str:
        out: list[str] = []
        for i, ch in enumerate(text):
            if ch == " " and self.rng.random() < profile.space_join_rate:
                continue
            out.append(ch)
            if (ch.isalpha() and 0 < i < len(text) - 1
                    and self.rng.random() < profile.space_split_rate):
                out.append(" ")
        return "".join(out)

    def _add_edge_noise(self, text: str, profile: NoiseProfile) -> str:
        if self.rng.random() < profile.edge_noise_rate:
            text = self.rng.choice(EDGE_NOISE) + " " + text
        if self.rng.random() < profile.edge_noise_rate:
            text = text + " " + self.rng.choice(EDGE_NOISE)
        return text

    def make_pair(self, clean: str, profile: NoiseProfile | None = None) -> dict[str, str]:
        """Return one ``{"noisy", "clean"}`` training example."""
        return {"noisy": self.corrupt(clean, profile), "clean": clean}


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Levenshtein distance normalised by reference length.

    Used to report how much noise was actually injected, and by the evaluation
    harness for CER before and after correction.
    """
    if not reference:
        return 0.0 if not hypothesis else 1.0
    previous = list(range(len(hypothesis) + 1))
    for i, r in enumerate(reference, start=1):
        current = [i]
        for j, h in enumerate(hypothesis, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (r != h)))
        previous = current
    return previous[-1] / len(reference)
