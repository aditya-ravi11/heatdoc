"""Metrics for the evaluation harness.

Everything here is deterministic and model-free except :func:`judge_faithfulness`,
which calls an LLM and is reported separately with the judge's identity attached.

The gold set is small (currently 19 entries, of which 4 are unanswerable), so
every aggregate is reported with its ``n`` and, where it is a proportion, a
bootstrap confidence interval. With this few questions the difference between
two ablation arms is frequently inside the interval, and a table that omits
that invites the reader to over-read the ranking.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from core.logging_utils import get_logger

log = get_logger(__name__)

_WORD_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


# --------------------------------------------------------------------------
# Gold set
# --------------------------------------------------------------------------

@dataclass
class GoldItem:
    """One evaluation question."""

    id: str
    question: str
    type: str
    answerable: bool
    expected_answer: str = ""
    expected_numbers: list[str] = field(default_factory=list)
    expected_pages: list[dict[str, Any]] = field(default_factory=list)
    notes: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GoldItem":
        """Rebuild from :meth:`to_dict` output."""
        return cls(
            id=d["id"], question=d["question"], type=d.get("type", "factual"),
            answerable=bool(d.get("answerable", True)),
            expected_answer=d.get("expected_answer", ""),
            expected_numbers=[str(n) for n in d.get("expected_numbers", [])],
            expected_pages=d.get("expected_pages", []),
            notes=d.get("notes", ""),
        )

    def matches_page(self, doc_id: str, page_number: int) -> bool:
        """Whether a retrieved chunk sits on an accepted source page.

        Several documents restate the same IMD criteria, and an answer spanning
        a page break may legitimately be found on either side, so the gold set
        lists every acceptable page rather than one.
        """
        return any(p["doc_id"] == doc_id and int(p["page"]) == int(page_number)
                   for p in self.expected_pages)


def load_gold(path: str | Path) -> list[GoldItem]:
    """Read ``gold.jsonl``.

    Raises:
        FileNotFoundError: if the gold set is absent.
        ValueError: on a malformed line, naming the line number.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"gold set not found: {p}")
    items: list[GoldItem] = []
    for i, line in enumerate(p.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            items.append(GoldItem.from_dict(json.loads(line)))
        except (json.JSONDecodeError, KeyError) as exc:
            raise ValueError(f"{p}:{i} is malformed: {exc}") from exc
    ids = [it.id for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate gold ids in {p}")
    return items


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------

def rank_of_first_hit(item: GoldItem, retrieved: Sequence[Any]) -> int | None:
    """1-based rank of the first retrieved chunk on an accepted page."""
    for rank, r in enumerate(retrieved, start=1):
        if item.matches_page(r.chunk.doc_id, r.chunk.page_number):
            return rank
    return None


def recall_at_k(ranks: Sequence[int | None], k: int) -> float:
    """Fraction of questions whose first hit falls within the top ``k``."""
    if not ranks:
        return 0.0
    return float(np.mean([1.0 if (r is not None and r <= k) else 0.0 for r in ranks]))


def mean_reciprocal_rank(ranks: Sequence[int | None]) -> float:
    """Mean of 1/rank over the first hits, counting misses as zero."""
    if not ranks:
        return 0.0
    return float(np.mean([1.0 / r if r else 0.0 for r in ranks]))


# --------------------------------------------------------------------------
# Answer quality
# --------------------------------------------------------------------------

def normalise(text: str) -> str:
    """Lowercase and collapse to alphanumeric tokens."""
    return " ".join(_WORD_RE.findall(text.lower()))


def numbers_in(text: str) -> set[str]:
    """Numeric literals, normalised so ``40`` and ``40.0`` compare equal."""
    out: set[str] = set()
    for raw in _NUMBER_RE.findall(text):
        try:
            out.add(f"{float(raw):g}")
        except ValueError:
            continue
    return out


def numeric_match(item: GoldItem, answer: str) -> float | None:
    """Fraction of the expected numbers present in the answer.

    Returns ``None`` when the item states no expected numbers, so the caller
    can exclude it rather than score it as zero.

    This is the strictest answer metric and the one that matters most for this
    corpus: a fluent answer that reports 45 C where the source says 40 C is
    worse than no answer at all.
    """
    if not item.expected_numbers:
        return None
    if not answer.strip():
        return 0.0
    found = numbers_in(answer)
    wanted = {f"{float(n):g}" for n in item.expected_numbers}
    return len(wanted & found) / len(wanted)


def fuzzy_match(expected: str, answer: str, threshold: float = 85.0) -> float:
    """Token-set similarity in ``[0, 1]``, thresholded to 0/1.

    Token-set rather than plain ratio because a correct answer is often a
    superset of the gold phrasing -- it may add a citation clause or a caveat --
    and a length-sensitive ratio would penalise that.
    """
    if not expected.strip():
        return 0.0
    if not answer.strip():
        return 0.0
    from rapidfuzz import fuzz

    score = fuzz.token_set_ratio(normalise(expected), normalise(answer))
    return 1.0 if score >= threshold else 0.0


def content_recall(expected: str, answer: str) -> float:
    """Fraction of the expected answer's content words present in the answer.

    A graded companion to :func:`fuzzy_match`, which is binary. Useful for the
    list-valued questions where partial recall is genuinely partial credit.
    """
    stop = {"the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "for",
            "with", "at", "on", "by", "be", "as", "that", "from", "when", "it"}
    wanted = {w for w in _WORD_RE.findall(expected.lower()) if w not in stop and len(w) > 1}
    if not wanted:
        return 0.0
    got = set(_WORD_RE.findall(answer.lower()))
    return len(wanted & got) / len(wanted)


# --------------------------------------------------------------------------
# Citation precision
# --------------------------------------------------------------------------

def citation_precision(answer: Any) -> float | None:
    """Fraction of cited chunks that actually support the claim citing them.

    Reads the verdicts already produced by :mod:`core.verify` rather than
    recomputing support, so this reports exactly the decisions the running
    system made. Returns ``None`` when verification did not run (Ablation 5's
    off arm) or when the answer made no claims -- distinguishing "no citations
    to judge" from "all citations wrong", which averaging would conflate.
    """
    verification = getattr(answer, "verification", {}) or {}
    if not verification.get("enabled", False):
        return None
    verdicts = verification.get("verdicts", [])
    if not verdicts:
        return None
    return float(np.mean([1.0 if v["supported"] else 0.0 for v in verdicts]))


def citation_page_precision(item: GoldItem, answer: Any) -> float | None:
    """Fraction of citations that point at an accepted gold page.

    Independent of :mod:`core.verify`, so it remains measurable when
    verification is disabled. Only meaningful for answerable items.
    """
    citations = getattr(answer, "citations", []) or []
    if not citations or not item.expected_pages:
        return None
    return float(np.mean([
        1.0 if item.matches_page(c.doc_id, c.page_number) else 0.0 for c in citations
    ]))


# --------------------------------------------------------------------------
# Abstention
# --------------------------------------------------------------------------

@dataclass
class AbstentionCounts:
    """Confusion matrix for the decision to answer.

    ``true_abstention`` is abstaining on an unanswerable question -- correct.
    ``false_abstention`` is abstaining on an answerable one -- a coverage loss.
    """

    true_abstentions: int = 0
    false_abstentions: int = 0
    answered_answerable: int = 0
    answered_unanswerable: int = 0

    @property
    def unanswerable_total(self) -> int:
        """Number of unanswerable questions seen."""
        return self.true_abstentions + self.answered_unanswerable

    @property
    def answerable_total(self) -> int:
        """Number of answerable questions seen."""
        return self.false_abstentions + self.answered_answerable

    @property
    def true_abstention_rate(self) -> float | None:
        """Share of unanswerable questions correctly abstained on."""
        n = self.unanswerable_total
        return self.true_abstentions / n if n else None

    @property
    def false_abstention_rate(self) -> float | None:
        """Share of answerable questions wrongly abstained on."""
        n = self.answerable_total
        return self.false_abstentions / n if n else None

    def update(self, answerable: bool, abstained: bool) -> None:
        """Record one decision against the confusion matrix."""
        if answerable and abstained:
            self.false_abstentions += 1
        elif answerable:
            self.answered_answerable += 1
        elif abstained:
            self.true_abstentions += 1
        else:
            self.answered_unanswerable += 1

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-safe dict."""
        return {
            "true_abstentions": self.true_abstentions,
            "false_abstentions": self.false_abstentions,
            "answered_answerable": self.answered_answerable,
            "answered_unanswerable": self.answered_unanswerable,
            "true_abstention_rate": self.true_abstention_rate,
            "false_abstention_rate": self.false_abstention_rate,
            "n_unanswerable": self.unanswerable_total,
            "n_answerable": self.answerable_total,
        }


# --------------------------------------------------------------------------
# OCR
# --------------------------------------------------------------------------

def character_error_rate(reference: str, hypothesis: str) -> float:
    """CER via jiwer, which the project already pins."""
    import jiwer

    if not reference.strip():
        return 0.0 if not hypothesis.strip() else 1.0
    return float(jiwer.cer(reference, hypothesis))


def word_error_rate(reference: str, hypothesis: str) -> float:
    """WER via jiwer, which the project already pins."""
    import jiwer

    if not reference.strip():
        return 0.0 if not hypothesis.strip() else 1.0
    return float(jiwer.wer(reference, hypothesis))


def load_ocr_gold(gold_dir: str | Path) -> dict[tuple[str, int], str]:
    """Load hand-transcribed pages keyed by ``(doc_id, page_number)``.

    Filenames follow ``<doc_id>__p<page>.txt``. Returns an empty mapping when
    none exist, which the runner reports as ``NOT_AVAILABLE`` rather than
    substituting a synthetic number.
    """
    directory = Path(gold_dir)
    if not directory.is_dir():
        return {}
    out: dict[tuple[str, int], str] = {}
    for path in sorted(directory.glob("*__p*.txt")):
        stem = path.stem
        try:
            doc_id, page_part = stem.rsplit("__p", 1)
            out[(doc_id, int(page_part))] = path.read_text()
        except ValueError:
            log.warning("skipping unparseable OCR gold filename", extra={"file": path.name})
    return out


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------

def bootstrap_ci(values: Sequence[float], samples: int = 1000, alpha: float = 0.05,
                 seed: int = 42) -> tuple[float, float]:
    """Percentile bootstrap interval for a mean.

    With a gold set this small the interval is wide, which is the honest
    message: most ablation differences here will not be separable.
    """
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    if arr.size == 1:
        return (float(arr[0]), float(arr[0]))
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(samples, arr.size), replace=True).mean(axis=1)
    return (float(np.percentile(means, 100 * alpha / 2)),
            float(np.percentile(means, 100 * (1 - alpha / 2))))


def summarise(values: Sequence[float | None], seed: int = 42) -> dict[str, Any]:
    """Mean, n, and a bootstrap interval, skipping ``None``."""
    kept = [v for v in values if v is not None]
    if not kept:
        return {"mean": None, "n": 0, "ci_low": None, "ci_high": None}
    low, high = bootstrap_ci(kept, seed=seed)
    return {"mean": float(np.mean(kept)), "n": len(kept),
            "ci_low": low, "ci_high": high}


def percentile_latency(values: Sequence[float]) -> dict[str, float | None]:
    """Median and p95, the two the brief asks for."""
    if not values:
        return {"median_ms": None, "p95_ms": None, "n": 0}
    arr = np.asarray(values, dtype=float)
    return {"median_ms": float(np.median(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "n": int(arr.size)}


# --------------------------------------------------------------------------
# LLM-as-judge
# --------------------------------------------------------------------------

def judge_faithfulness(item: GoldItem, answer: Any, cfg: Any,
                       backend: Any | None = None) -> dict[str, Any]:
    """Ask an LLM whether the answer is supported by the evidence it was given.

    Faithfulness only: not correctness, completeness, or style. The judge's
    identity is returned alongside the score and written into every results row,
    because by default the judge is the same model that produced the answer and
    a reader must be able to see that.

    Returns a dict with ``faithful`` (1/0 or ``None`` on failure), the judge
    model, and the raw reason.
    """
    from core.generate import format_evidence, load_prompt
    from core.llm import LLMError, extract_json, get_backend

    if answer.abstained or not answer.answer.strip():
        return {"faithful": None, "skipped": "abstained", "judge_backend": None,
                "judge_model": None}

    judge_backend_name = str(cfg.get("eval.judge.backend", "ollama"))
    backend = backend or get_backend(cfg, name=judge_backend_name)
    template = load_prompt(cfg, "eval.judge.prompt_file")
    prompt = template.format(
        evidence=format_evidence(answer.evidence, cfg),
        question=item.question,
        answer=answer.answer,
    )
    try:
        response = backend.complete(prompt, json_mode=True)
        payload = extract_json(response.text)
    except (LLMError, ValueError) as exc:
        log.warning("judge failed", extra={"item": item.id, "error": str(exc)})
        return {"faithful": None, "error": str(exc),
                "judge_backend": judge_backend_name, "judge_model": getattr(backend, "model", None)}

    raw = payload.get("faithful")
    faithful = 1 if raw in (1, True, "1", "true", "yes") else 0 if raw in (0, False, "0", "false", "no") else None
    return {
        "faithful": faithful,
        "unsupported_statements": payload.get("unsupported_statements", []),
        "reason": payload.get("reason", ""),
        "judge_backend": judge_backend_name,
        "judge_model": getattr(backend, "model", None),
        "judge_self_graded": judge_backend_name == str(cfg.get("llm.backend", "ollama")),
    }
