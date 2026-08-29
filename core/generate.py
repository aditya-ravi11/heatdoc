"""Stage 8: grounded generation with a strict output schema.

Evidence is presented as a numbered block and the model is required to attach
evidence ids to every claim it makes. That numbering is the whole mechanism
behind the citation contract: an id is an index into the evidence list actually
sent to the model, so a citation can always be resolved back to a chunk, and
through the chunk to a document, page, and bounding box.

Output is JSON validated against a fixed shape. Small instruction-tuned models
fail that shape often enough that one retry is built in, with the validation
error fed back so the retry is informed rather than a blind resample. If the
second attempt also fails, the system abstains -- an unparseable answer is
treated as no answer, never as free text to show the user.

Abstention has two entry points. Pre-generation, when retrieval is too weak or
the supporting evidence is mostly low-confidence OCR, the model is never called
at all. Post-generation, the model may abstain itself. Both are recorded with a
machine-readable reason so the abstention rates in the paper can be broken down
by cause.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from core.config import Config
from core.llm import LLMBackend, LLMError, LLMResponse, extract_json, get_backend
from core.logging_utils import StageTimer, get_logger
from core.retrieve import Retrieved

log = get_logger(__name__)


class AbstainReason(str, Enum):
    """Why the system declined to answer. Recorded verbatim in results rows."""

    NO_EVIDENCE = "no_evidence"
    WEAK_RETRIEVAL = "weak_retrieval"
    LOW_OCR_CONFIDENCE = "low_ocr_confidence"
    MODEL_ABSTAINED = "model_abstained"
    SCHEMA_INVALID = "schema_invalid"
    VERIFICATION_FAILED = "verification_failed"
    BACKEND_ERROR = "backend_error"


@dataclass
class Claim:
    """One factual statement and the evidence ids the model attributed it to."""

    text: str
    evidence_ids: list[int]

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-safe dict."""
        return {"text": self.text, "evidence_ids": self.evidence_ids}


@dataclass
class Citation:
    """A resolved evidence id: the chunk it points at, with full provenance.

    This is what the frontend renders as a citation chip and what the page
    viewer draws a box from.
    """

    evidence_id: int
    chunk_id: str
    doc_id: str
    page_number: int
    bbox: dict[str, Any]
    route: str
    mean_conf: float
    min_conf: float
    heading: str | None
    snippet: str

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-safe dict."""
        return {
            "evidence_id": self.evidence_id, "chunk_id": self.chunk_id, "doc_id": self.doc_id,
            "page_number": self.page_number, "bbox": self.bbox, "route": self.route,
            "mean_conf": self.mean_conf, "min_conf": self.min_conf,
            "heading": self.heading, "snippet": self.snippet,
        }


@dataclass
class Answer:
    """The full generation result, including everything needed to audit it."""

    answer: str
    claims: list[Claim]
    citations: list[Citation]
    abstained: bool
    reason: str
    abstain_reason: AbstainReason | None = None
    evidence: list[Retrieved] = field(default_factory=list)
    llm: LLMResponse | None = None
    schema_retries: int = 0
    verification: dict[str, Any] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-safe dict."""
        payload: dict[str, Any] = {
            "answer": self.answer,
            "claims": [c.to_dict() for c in self.claims],
            "citations": [c.to_dict() for c in self.citations],
            "abstained": self.abstained,
            "reason": self.reason,
            "abstain_reason": self.abstain_reason.value if self.abstain_reason else None,
            "evidence": [e.to_dict() for e in self.evidence],
            "schema_retries": self.schema_retries,
            "verification": self.verification,
            "timings_ms": self.timings_ms,
        }
        if self.llm:
            payload.update(self.llm.provenance())
        return payload


def format_evidence(results: Sequence[Retrieved], cfg: Config) -> str:
    """Render retrieved chunks as the numbered block the prompt refers to.

    Ids are 1-based and positional: evidence id ``n`` is ``results[n - 1]``.
    Provenance is shown inline so the model can attribute correctly, and the
    OCR marker is included deliberately -- the prompt instructs the model to
    abstain on garbled supporting text, which it cannot do without knowing
    which evidence came off a scan.
    """
    max_chars = int(cfg.get("generate.max_evidence_chars", 1400))
    blocks: list[str] = []
    for i, r in enumerate(results, start=1):
        text = r.chunk.text
        if len(text) > max_chars:
            text = text[:max_chars] + " ...[truncated]"
        source = f"{r.chunk.doc_id}, page {r.chunk.page_number}"
        marker = ""
        if r.chunk.route.value == "ocr":
            marker = f" [read by OCR, mean confidence {r.chunk.mean_conf:.0f}%]"
        heading = f"\nSection: {r.chunk.heading}" if r.chunk.heading else ""
        blocks.append(f"[{i}] Source: {source}{marker}{heading}\n{text}")
    return "\n\n".join(blocks)


def load_prompt(cfg: Config, dotted: str) -> str:
    """Read a prompt template named in the config.

    Raises:
        FileNotFoundError: naming the config key, so a missing prompt is
            traceable to the setting that asked for it.
    """
    rel = str(cfg.require(dotted))
    path = Path(rel)
    if not path.is_absolute():
        from core.config import REPO_ROOT
        path = REPO_ROOT / rel
    if not path.exists():
        raise FileNotFoundError(f"prompt file for {dotted!r} not found: {path}")
    return path.read_text()


def _normalise(text: str) -> str:
    """Lowercase, strip punctuation and collapse whitespace, for echo detection."""
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def is_question_echo(claim_text: str, question: str) -> bool:
    """True when a claim is the question restated rather than an assertion.

    Small instruction-tuned models frequently fill ``claims`` with the question
    itself. Left alone this produces a false pass in verification -- the
    question shares most of its content words with the evidence that answers
    it, so overlap checks succeed and citation precision is silently inflated.
    Catching it here turns a corrupted metric into an honest schema retry.
    """
    claim = claim_text.strip()
    if not claim:
        return False
    if claim.endswith("?"):
        return True
    a, b = _normalise(claim), _normalise(question)
    if not a or not b:
        return False
    if a == b:
        return True
    a_words, b_words = set(a.split()), set(b.split())
    return bool(b_words) and len(a_words & b_words) / len(b_words) >= 0.9 and len(a_words) <= len(b_words) + 2


def repair_question_echo(payload: dict[str, Any], question: str) -> dict[str, Any] | None:
    """Rewrite claims that merely restate the question, using the model's answer.

    The echo guard is right that a question-shaped claim must never pass as a
    verified claim: the question shares most of its content words with the
    evidence that answers it, so overlap checks succeed and citation precision
    is inflated. But rejecting the whole response is the wrong remedy. Measured
    over the gold set, 34 of 42 schema failures were echoes, and because
    llama3.2:3b repeats the mistake on retry, 7 of 15 answerable questions
    abstained outright -- while their ``answer`` field held a perfectly good
    statement.

    So on the final attempt the echoed claim text is replaced by the answer
    sentence the model already wrote. Nothing is invented: that sentence is the
    model's own assertion and its evidence ids are unchanged, and
    :mod:`core.verify` still has to confirm it against the chunks it cites.

    Returns:
        A repaired payload, or ``None`` when there is nothing usable to repair
        with -- no answer text, no claims, or every claim still an echo.
    """
    answer = str(payload.get("answer", "")).strip()
    claims = payload.get("claims")
    if not answer or not isinstance(claims, list) or not claims:
        return None
    if is_question_echo(answer, question):
        return None

    repaired: list[dict[str, Any]] = []
    for claim in claims:
        if not isinstance(claim, dict):
            return None
        text = str(claim.get("text", ""))
        repaired.append({**claim, "text": answer if is_question_echo(text, question) else text})
    return {**payload, "claims": repaired}


def validate_schema(payload: dict[str, Any], evidence_count: int,
                    question: str | None = None) -> tuple[bool, str]:
    """Check a parsed model response against the required shape.

    Args:
        question: When given, claims that merely restate it are rejected. See
            :func:`is_question_echo`.

    Returns:
        ``(ok, error_message)``. The message is fed back to the model on retry,
        so it is written to be actionable rather than merely descriptive.
    """
    for key in ("answer", "claims", "abstained"):
        if key not in payload:
            return False, f"missing required key {key!r}"

    if not isinstance(payload["abstained"], bool):
        return False, "'abstained' must be true or false, not a string"
    if not isinstance(payload["answer"], str):
        return False, "'answer' must be a string"
    if not isinstance(payload.get("reason", ""), str):
        return False, "'reason' must be a string"
    if not isinstance(payload["claims"], list):
        return False, "'claims' must be a list"

    if payload["abstained"]:
        return True, ""

    if not payload["answer"].strip():
        return False, "'answer' is empty but 'abstained' is false; either answer or abstain"
    if not payload["claims"]:
        return False, "'claims' is empty but 'abstained' is false; every answer needs at least one cited claim"

    for i, claim in enumerate(payload["claims"]):
        if not isinstance(claim, dict):
            return False, f"claim {i} must be an object with 'text' and 'evidence_ids'"
        if not isinstance(claim.get("text", ""), str) or not claim.get("text", "").strip():
            return False, f"claim {i} has no 'text'"
        ids = claim.get("evidence_ids")
        if not isinstance(ids, list) or not ids:
            return False, f"claim {i} must cite at least one evidence id in 'evidence_ids'"
        if question and is_question_echo(claim["text"], question):
            return False, (f"claim {i} restates the question instead of asserting a fact from the "
                           f"evidence; write the answer as a statement")
        for eid in ids:
            if not isinstance(eid, int) or isinstance(eid, bool):
                return False, f"claim {i} has a non-integer evidence id {eid!r}"
            if not 1 <= eid <= evidence_count:
                return False, (f"claim {i} cites evidence id {eid}, but only ids 1..{evidence_count} "
                               f"exist; cite only the evidence you were given")
    return True, ""


def resolve_citations(claims: Sequence[Claim], results: Sequence[Retrieved]) -> list[Citation]:
    """Turn cited evidence ids into resolved citations, de-duplicated in order."""
    seen: set[int] = set()
    citations: list[Citation] = []
    for claim in claims:
        for eid in claim.evidence_ids:
            if eid in seen or not 1 <= eid <= len(results):
                continue
            seen.add(eid)
            r = results[eid - 1]
            citations.append(Citation(
                evidence_id=eid, chunk_id=r.chunk.chunk_id, doc_id=r.chunk.doc_id,
                page_number=r.chunk.page_number, bbox=r.chunk.bbox.to_dict(),
                route=r.chunk.route.value, mean_conf=r.chunk.mean_conf,
                min_conf=r.chunk.min_conf, heading=r.chunk.heading,
                snippet=r.chunk.text[:300],
            ))
    return citations


def _abstention(reason_code: AbstainReason, reason: str,
                evidence: Sequence[Retrieved], **extra: Any) -> Answer:
    """Build an abstaining :class:`Answer`."""
    log.info("abstained", extra={"abstain_reason": reason_code.value, "reason": reason})
    return Answer(answer="", claims=[], citations=[], abstained=True, reason=reason,
                  abstain_reason=reason_code, evidence=list(evidence), **extra)


def corpus_similarity_of(results: Sequence[Retrieved]) -> float | None:
    """Read the mode-independent gate signal off the retrieved results.

    ``core.retrieve.retrieve`` stamps the same corpus-wide similarity onto
    every result it returns, so any one of them carries it.
    """
    for r in results:
        if r.corpus_similarity is not None:
            return r.corpus_similarity
    return None


def should_abstain_early(results: Sequence[Retrieved], cfg: Config) -> tuple[bool, AbstainReason, str]:
    """Decide whether to abstain before spending a generation call.

    Two pre-generation gates, both configurable and both disabled together by
    ``verify.abstain.enabled: false`` for Ablation 5:

    * Retrieval too weak -- the best candidate scores below a floor, so the
      corpus probably does not contain the answer.
    * Evidence too damaged -- the supporting chunks are mostly low-confidence
      OCR, so any number read from them is unreliable.
    """
    if not results:
        return True, AbstainReason.NO_EVIDENCE, "retrieval returned no candidates"
    if not bool(cfg.get("verify.abstain.enabled", True)):
        return False, AbstainReason.NO_EVIDENCE, ""

    # Gate on cosine similarity, never on Retrieved.score: score means a
    # different thing in each retrieval mode, so a floor on it would make this
    # decision an artifact of Ablation 3 rather than a property of the corpus.
    # See core.retrieve.attach_dense_similarity.
    min_similarity = float(cfg.get("verify.abstain.min_top_similarity", 0.55))
    best = corpus_similarity_of(results)
    if best is None:
        log.warning("no corpus similarity available; retrieval-strength gate skipped")
    elif best < min_similarity:
        return (True, AbstainReason.WEAK_RETRIEVAL,
                f"best passage similarity {best:.3f} is below the {min_similarity} floor; "
                f"the corpus does not appear to cover this question")

    min_conf = float(cfg.get("verify.abstain.min_evidence_mean_conf", 55.0))
    considered = results[:int(cfg.get("generate.max_evidence", 8))]
    mean_conf = float(np.mean([r.chunk.mean_conf for r in considered]))
    if mean_conf < min_conf:
        return (True, AbstainReason.LOW_OCR_CONFIDENCE,
                f"supporting evidence has mean OCR confidence {mean_conf:.1f}%, below the "
                f"{min_conf}% floor; the text may contain character errors")
    return False, AbstainReason.NO_EVIDENCE, ""


def generate(
    question: str,
    results: Sequence[Retrieved],
    cfg: Config,
    backend: LLMBackend | None = None,
    prompt_key: str = "generate.prompt_file",
    prompt_vars: dict[str, Any] | None = None,
) -> Answer:
    """Generate a grounded, cited answer from retrieved evidence.

    Args:
        results: Retrieved chunks, best first. Truncated to
            ``generate.max_evidence``.
        prompt_key: Config key naming the template. The advisory mode passes
            its own template through this rather than duplicating the loop.
        prompt_vars: Extra template variables, for the advisory mode.

    Returns:
        An :class:`Answer`, which may be an abstention. Never raises for
        ordinary model misbehaviour; only a configuration error propagates.
    """
    timings: dict[str, float] = {}
    evidence = list(results[:int(cfg.get("generate.max_evidence", 8))])

    abstain, code, why = should_abstain_early(evidence, cfg)
    if abstain:
        return _abstention(code, why, evidence, timings_ms=timings)

    template = load_prompt(cfg, prompt_key)
    rendered = template.format(
        evidence=format_evidence(evidence, cfg), question=question, **(prompt_vars or {})
    )

    backend = backend or get_backend(cfg)
    max_retries = int(cfg.get("generate.schema_retries", 1))
    prompt = rendered
    last_error = ""
    response: LLMResponse | None = None

    for attempt in range(max_retries + 1):
        try:
            with StageTimer("generate.llm", log, attempt=attempt) as t:
                response = backend.complete(prompt, json_mode=True)
            timings["generate.llm"] = timings.get("generate.llm", 0.0) + t["elapsed_ms"]
        except LLMError as exc:
            # A backend failure is surfaced as an abstention rather than a
            # crash so a sweep completes, but it is never silently retried
            # against a different backend.
            return _abstention(AbstainReason.BACKEND_ERROR, str(exc), evidence, timings_ms=timings)

        try:
            payload = extract_json(response.text)
        except ValueError as exc:
            last_error = f"output was not valid JSON: {exc}"
            payload = None

        if payload is not None:
            ok, error = validate_schema(payload, len(evidence), question=question)
            if ok:
                claims = [Claim(c["text"], list(c["evidence_ids"]))
                          for c in payload["claims"]] if not payload["abstained"] else []
                if payload["abstained"]:
                    return _abstention(
                        AbstainReason.MODEL_ABSTAINED,
                        payload.get("reason", "") or "the model judged the evidence insufficient",
                        evidence, llm=response, schema_retries=attempt, timings_ms=timings,
                    )
                return Answer(
                    answer=payload["answer"].strip(), claims=claims,
                    citations=resolve_citations(claims, evidence), abstained=False,
                    reason=payload.get("reason", ""), evidence=evidence, llm=response,
                    schema_retries=attempt, timings_ms=timings,
                )
            last_error = error

        if payload is not None and attempt >= max_retries:
            # Retries exhausted. Salvage an echo-only failure rather than
            # discarding an answer whose prose is sound; see
            # :func:`repair_question_echo`.
            repaired = repair_question_echo(payload, question)
            if repaired is not None:
                ok, error = validate_schema(repaired, len(evidence), question=question)
                if ok and not repaired["abstained"]:
                    claims = [Claim(c["text"], list(c["evidence_ids"])) for c in repaired["claims"]]
                    log.info("repaired question-echo claims after retry",
                             extra={"claims": len(claims)})
                    return Answer(
                        answer=repaired["answer"].strip(), claims=claims,
                        citations=resolve_citations(claims, evidence), abstained=False,
                        reason=repaired.get("reason", ""), evidence=evidence, llm=response,
                        schema_retries=attempt, timings_ms=timings,
                    )

        if attempt < max_retries:
            log.warning("schema validation failed; retrying",
                        extra={"attempt": attempt, "error": last_error})
            prompt = (
                f"{rendered}\n\n"
                f"Your previous reply was rejected: {last_error}\n"
                f"Reply again with ONLY the JSON object in the required shape."
            )

    return _abstention(
        AbstainReason.SCHEMA_INVALID,
        f"model did not produce a valid response after {max_retries + 1} attempts: {last_error}",
        evidence, llm=response, schema_retries=max_retries, timings_ms=timings,
    )
