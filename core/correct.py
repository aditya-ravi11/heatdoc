"""Stage 4: OCR post-correction with the fine-tuned byt5-small.

This is the component we train ourselves. ByT5 operates on raw bytes rather
than subword tokens, which suits OCR noise: a subword tokenizer shatters
``Tamporature`` into fragments that share almost nothing with ``Temperature``,
while at byte level the two strings are a handful of edits apart.

Correction is applied selectively. Lines whose OCR confidence is at or above
``correct.apply_below_conf`` are passed through untouched, because a generative
model asked to "correct" already-correct text is a source of new errors, not a
fix for old ones. Half of this corpus's OCR lines sit at 87% confidence or
better, so most text should never reach the model at all.

Both texts are kept. :attr:`core.schemas.Line.corrected_text` holds the model's
output and :attr:`~core.schemas.Line.text` keeps the raw OCR, so the
raw-vs-corrected retrieval ablation can index either, and CER can be reported
before and after on the same lines.

The weights are produced by ``train/ocr_correction_colab.ipynb`` and exported to
``models/ocr_corrector/``. If they are absent the pipeline says so and continues
uncorrected rather than silently substituting the untrained base model, which
would look like a working corrector while measuring nothing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from core.config import Config
from core.logging_utils import StageTimer, get_logger

log = get_logger(__name__)

REQUIRED_FILES = ("config.json",)
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


class CorrectorUnavailable(RuntimeError):
    """Raised when the fine-tuned weights are missing or unloadable."""


def resolve_device(requested: str) -> str:
    """Pick a torch device.

    ``auto`` prefers MPS on Apple Silicon and falls back to CPU. There is no
    CUDA path: the brief requires this to run on a MacBook Air.
    """
    import torch

    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def model_dir(cfg: Config) -> Path:
    """Resolved directory holding the fine-tuned corrector weights."""
    raw = Path(str(cfg.get("correct.model_dir", "models/ocr_corrector")))
    if raw.is_absolute():
        return raw
    from core.config import REPO_ROOT
    return REPO_ROOT / raw


def weights_available(cfg: Config) -> bool:
    """True when a fine-tuned checkpoint is present on disk."""
    directory = model_dir(cfg)
    if not directory.is_dir():
        return False
    if not all((directory / f).exists() for f in REQUIRED_FILES):
        return False
    return any((directory / w).exists() for w in WEIGHT_FILES)


@dataclass
class CorrectionStats:
    """What the corrector did to a batch, for the ablation table."""

    lines_seen: int = 0
    lines_corrected: int = 0
    lines_skipped_high_conf: int = 0
    # Rejected for being too short to condition on, not for being clean. Kept
    # separate because collapsing the two would report a length rejection as a
    # confidence one, and the gate in results/correction_gate_calibration.csv
    # is chosen on exactly that distinction.
    lines_skipped_too_short: int = 0
    lines_changed: int = 0
    chars_in: int = 0
    chars_out: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-safe dict."""
        return {
            "lines_seen": self.lines_seen, "lines_corrected": self.lines_corrected,
            "lines_skipped_high_conf": self.lines_skipped_high_conf,
            "lines_skipped_too_short": self.lines_skipped_too_short,
            "lines_changed": self.lines_changed,
            "chars_in": self.chars_in, "chars_out": self.chars_out,
            "change_rate": round(self.lines_changed / self.lines_corrected, 4)
            if self.lines_corrected else 0.0,
        }


def _longest_repeat_run(text: str, unit: int) -> int:
    """Longest run of one repeated ``unit``-character substring."""
    best = 0
    for i in range(len(text) - unit + 1):
        piece = text[i:i + unit]
        if not piece.strip():
            continue
        n, j = 1, i + unit
        while text[j:j + unit] == piece:
            n += 1
            j += unit
        best = max(best, n)
    return best


def is_degenerate(raw: str, corrected: str, char_run: int = 6, word_run: int = 3) -> bool:
    """Did the corrector collapse into a repetition loop rather than correct?

    Greedy decoding on a byte-level model is prone to emitting one token until
    it hits the length ceiling. On this corpus that produced 192 underscores
    where the raw line read ``|___ 35] KERALA AND MAHE`` -- a readable state
    name replaced by nothing. The usual remedies do not transfer: at byte level
    ``no_repeat_ngram_size=3`` forbids ordinary English (``"he "`` recurs
    constantly) and ``repetition_penalty`` penalises reusing common letters.

    So the loop is detected after the fact instead, in the two forms observed:
    a repeated character run, and a repeated word. Both are judged *relative to
    the input* -- a row of dots in a table of contents is legitimate when the
    raw line already had one, and only a repetition the model invented counts.

    Thresholds come from the corpus: the longest repeat-run in real raw OCR
    here is 28 characters, and 99% of corrected lines sit at 3 or below, so a
    run of 6 that the input did not have is outside the observed distribution.
    """
    if not corrected.strip():
        return bool(raw.strip())
    for unit in (1, 2):
        if (_longest_repeat_run(corrected, unit) >= char_run
                and _longest_repeat_run(corrected, unit) > _longest_repeat_run(raw, unit)):
            return True
    words = corrected.split()
    raw_words = raw.split()

    def max_word_run(seq: list[str]) -> int:
        best = run = 1
        for a, b in zip(seq, seq[1:]):
            run = run + 1 if a == b else 1
            best = max(best, run)
        return best

    return len(words) > 1 and max_word_run(words) >= word_run > max_word_run(raw_words)


class OCRCorrector:
    """Wraps the fine-tuned byt5-small checkpoint.

    Loading is lazy so that importing this module costs nothing when correction
    is disabled, which is the case for most ablation arms.
    """

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.dir = model_dir(cfg)
        self.device = resolve_device(str(cfg.get("correct.device", "auto")))
        self.max_input_chars = int(cfg.get("correct.max_input_chars", 512))
        self.max_new_tokens = int(cfg.get("correct.max_new_tokens", 640))
        self.batch_size = int(cfg.get("correct.batch_size", 8))
        self.num_beams = int(cfg.get("correct.num_beams", 1))
        self.token_margin = int(cfg.get("correct.max_new_token_margin", 24))
        self.apply_below_conf = float(cfg.get("correct.apply_below_conf", 90.0))
        self._model: Any = None
        self._tokenizer: Any = None

    def load(self) -> None:
        """Load tokenizer and weights.

        Raises:
            CorrectorUnavailable: naming the notebook that produces the weights.
                Never silently substitutes the untrained base model -- that
                would produce a corrector-shaped object that corrects nothing,
                and an ablation row that means nothing.
        """
        if self._model is not None:
            return
        if not weights_available(self.cfg):
            raise CorrectorUnavailable(
                f"no fine-tuned OCR corrector at {self.dir}\n"
                f"Train it in train/ocr_correction_colab.ipynb and export the checkpoint "
                f"there, or set correct.enabled: false to run without stage 4.\n"
                f"The untrained {self.cfg.get('correct.base_model')!r} is deliberately not "
                f"used as a fallback: it would look like a corrector while correcting nothing."
            )
        import torch
        from transformers import AutoTokenizer, T5ForConditionalGeneration

        with StageTimer("correct.load", log, device=self.device):
            self._tokenizer = AutoTokenizer.from_pretrained(str(self.dir))
            self._model = T5ForConditionalGeneration.from_pretrained(str(self.dir))
            self._model.to(self.device)
            self._model.eval()
        log.info("OCR corrector loaded", extra={"dir": str(self.dir), "device": self.device})

    def correct_batch(self, texts: Sequence[str]) -> list[str]:
        """Correct a batch of noisy lines.

        Returns the model's output, one per input, in order. An input longer
        than ``max_input_chars`` is returned unchanged rather than truncated:
        a truncated correction would silently delete text, which is worse than
        leaving the noise in place.
        """
        self.load()
        import torch

        out: list[str] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start:start + self.batch_size])
            passthrough = [i for i, t in enumerate(batch) if len(t) > self.max_input_chars]
            to_run = [t for i, t in enumerate(batch) if i not in set(passthrough)]

            generated: list[str] = []
            if to_run:
                encoded = self._tokenizer(to_run, return_tensors="pt", padding=True,
                                          truncation=True, max_length=self.max_input_chars)
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                # Budget the decoder by the *input* it is correcting, not by a
                # flat ceiling. Correction is length-preserving, so a 16-byte
                # line needs ~16 bytes out; giving it the full 192 is what let
                # greedy decoding run away -- "|___ 35] KERALA AND MAHE" came
                # back as 192 underscores, deleting a readable state name.
                # Measured over this corpus, the longest legitimate repeat-run
                # in raw OCR is 28 characters; corrected output reached 192,
                # which is exactly this ceiling.
                budget = min(self.max_new_tokens,
                             max(len(t.encode("utf-8")) for t in to_run) + self.token_margin)
                with torch.no_grad():
                    ids = self._model.generate(**encoded, max_new_tokens=budget,
                                               num_beams=self.num_beams, do_sample=False)
                generated = self._tokenizer.batch_decode(ids, skip_special_tokens=True)

            it = iter(generated)
            for i, original in enumerate(batch):
                if i in set(passthrough):
                    out.append(original)
                    continue
                candidate = next(it, original)
                # Containment, as promised in scripts/apply_correction.py: a
                # correction that degenerated into repetition is worse than the
                # noise it replaced, so fall back to the raw line.
                out.append(original if is_degenerate(original, candidate) else candidate)
        return out


def should_correct(mean_conf: float, cfg: Config, text: str | None = None) -> bool:
    """Whether a line is worth routing through the correction model.

    Three gates, all measured on this corpus rather than assumed:

    ``apply_below_conf``
        Skip text that is already clean. Asking a generative model to fix
        correct text creates errors rather than removing them.
    ``min_chars``
        Skip short fragments. This turned out to be the gate that matters. Of
        the 4,318 lines the confidence gate alone admitted, 5.5% lost more than
        30% of their characters to "correction" -- the model deleting rather
        than repairing. Requiring 25 characters cuts that to 0.2%, because the
        damage is concentrated almost entirely in fragments like ``u``,
        ``oon oe`` and ``EAI AC TTIOIN) ANY``, which carry too little context to
        repair and which the model rewrites into confident nonsense.
    ``apply_above_conf``
        Skip the unrepairable floor. Below roughly 40% confidence this corpus is
        not damaged English at all: it is chart axes, rotated captions, and
        Odia, Gujarati and Hindi pages run through an English-only Tesseract.
        No correction model can recover those, and asking it to only invites
        hallucination.

    Args:
        text: The line text. When omitted the length gate is skipped, which
            keeps the old single-argument call sites working.
    """
    if mean_conf >= float(cfg.get("correct.apply_below_conf", 90.0)):
        return False
    if mean_conf < float(cfg.get("correct.apply_above_conf", 0.0)):
        return False
    if text is not None and len(text.strip()) < int(cfg.get("correct.min_chars", 0)):
        return False
    return True


def correct_document(doc: Any, cfg: Config, corrector: OCRCorrector | None = None) -> CorrectionStats:
    """Populate ``corrected_text`` on every OCR line worth correcting.

    Mutates ``doc`` in place and returns what it did. Text-layer lines are never
    touched: they have no OCR error to fix.

    Raises:
        CorrectorUnavailable: if the weights are missing. Callers that want to
            degrade gracefully should check :func:`weights_available` first.
    """
    from core.schemas import Route

    stats = CorrectionStats()
    if not bool(cfg.get("correct.enabled", True)):
        return stats

    corrector = corrector or OCRCorrector(cfg)
    targets: list[Any] = []
    for page in doc.pages:
        if page.routing.route is not Route.OCR:
            continue
        for block in page.blocks:
            for line in block.lines:
                if not line.text.strip():
                    continue
                stats.lines_seen += 1
                if should_correct(line.mean_conf, cfg, line.text):
                    targets.append(line)
                elif len(line.text.strip()) < int(cfg.get("correct.min_chars", 0)):
                    stats.lines_skipped_too_short += 1
                else:
                    stats.lines_skipped_high_conf += 1

    if not targets:
        return stats

    with StageTimer("correct", log, lines=len(targets)):
        corrected = corrector.correct_batch([ln.text for ln in targets])

    for line, new_text in zip(targets, corrected):
        line.corrected_text = new_text
        stats.lines_corrected += 1
        stats.chars_in += len(line.text)
        stats.chars_out += len(new_text)
        if new_text != line.text:
            stats.lines_changed += 1

    log.info("document corrected", extra={"doc_id": getattr(doc, "doc_id", "?"), **stats.to_dict()})
    return stats
