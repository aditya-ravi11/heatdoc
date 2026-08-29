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
    lines_changed: int = 0
    chars_in: int = 0
    chars_out: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-safe dict."""
        return {
            "lines_seen": self.lines_seen, "lines_corrected": self.lines_corrected,
            "lines_skipped_high_conf": self.lines_skipped_high_conf,
            "lines_changed": self.lines_changed,
            "chars_in": self.chars_in, "chars_out": self.chars_out,
            "change_rate": round(self.lines_changed / self.lines_corrected, 4)
            if self.lines_corrected else 0.0,
        }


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
                with torch.no_grad():
                    ids = self._model.generate(**encoded, max_new_tokens=self.max_new_tokens,
                                               num_beams=self.num_beams, do_sample=False)
                generated = self._tokenizer.batch_decode(ids, skip_special_tokens=True)

            it = iter(generated)
            for i, original in enumerate(batch):
                out.append(original if i in set(passthrough) else next(it, original))
        return out


def should_correct(mean_conf: float, cfg: Config) -> bool:
    """Whether a line at this confidence is worth routing through the model."""
    return mean_conf < float(cfg.get("correct.apply_below_conf", 90.0))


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
                if should_correct(line.mean_conf, cfg):
                    targets.append(line)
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
