"""Stage 9: post-generation verification.

The model is instructed to cite its evidence, but instruction is not a
guarantee: it can cite an id that does not exist, cite a chunk that does not
actually contain the claim, or assert something with no citation at all. This
stage checks the citations rather than trusting them, and is the difference
between a system that displays citations and one whose citations mean something.

Three checks per claim:

1. **Resolution** -- every cited id exists in the evidence that was sent.
2. **Support** -- the claim shares meaningful lexical or semantic overlap with
   at least one chunk it cites. Either signal suffices: lexical catches exact
   numbers and proper nouns, semantic catches faithful paraphrase.
3. **Numeric containment** -- any number in the claim appears in a cited chunk.
   This check exists because it is the failure that matters most here. A
   paraphrase that scores well on both overlap signals can still contain "45"
   where the source said "40", and in a heat advisory that is the difference
   between guidance and harm.

Unsupported claims are stripped or trigger an abstention, per
``verify.on_unsupported_claim``. Every decision is logged with its scores so
the citation-precision number in the paper can be audited claim by claim.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from core.config import Config
from core.generate import AbstainReason, Answer, Claim, resolve_citations
from core.logging_utils import StageTimer, get_logger
from core.retrieve import Retrieved

log = get_logger(__name__)

# Words carrying no discriminative power for support checking. Deliberately
# small: an aggressive stop list would strip domain terms that matter here.
_STOPWORDS = frozenset("""
a an the and or but if of to in on at by for with from as is are was were be been
being it its this that these those there their they them he she his her you your
we our i me my not no nor so than then thus which who whom whose what when where
how why all any both each few more most other some such only own same too very
can will just should now shall may might must do does did done have has had
""".split())

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_WORD_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")


@dataclass
class ClaimVerdict:
    """The outcome of verifying one claim, with the scores behind it."""

    claim: Claim
    supported: bool
    reason: str
    lexical_overlap: float = 0.0
    semantic_similarity: float = 0.0
    unresolved_ids: list[int] = field(default_factory=list)
    missing_numbers: list[str] = field(default_factory=list)
    best_evidence_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-safe dict."""
        return {
            "text": self.claim.text, "evidence_ids": self.claim.evidence_ids,
            "supported": self.supported, "reason": self.reason,
            "lexical_overlap": round(self.lexical_overlap, 4),
            "semantic_similarity": round(self.semantic_similarity, 4),
            "unresolved_ids": self.unresolved_ids, "missing_numbers": self.missing_numbers,
            "best_evidence_id": self.best_evidence_id,
        }


def content_words(text: str) -> set[str]:
    """Lowercase content tokens, stopwords removed."""
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS and len(w) > 1}


def lexical_overlap(claim: str, evidence: str) -> float:
    """Containment of the claim's content words within the evidence.

    Containment rather than Jaccard: a claim is typically far shorter than the
    chunk supporting it, and Jaccard would penalise a perfectly supported claim
    simply for being concise.
    """
    claim_words = content_words(claim)
    if not claim_words:
        return 0.0
    return len(claim_words & content_words(evidence)) / len(claim_words)


def numbers_in(text: str) -> set[str]:
    """Numeric literals, normalised so ``40`` and ``40.0`` compare equal."""
    out: set[str] = set()
    for raw in _NUMBER_RE.findall(text):
        try:
            out.add(f"{float(raw):g}")
        except ValueError:
            continue
    return out


# A lost degree sign merges the temperature with its unit: "37°C" is extracted
# from the PDF text layer as "370 C". Matched against the digits that precede an
# optional space and a C.
_DEGREE_MERGED_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[°oO]?\s*C\b")


def degree_recovered_numbers(text: str) -> set[str]:
    """Numbers in ``text``, plus temperatures whose degree sign was lost.

    PyMuPDF and Tesseract both routinely drop the degree symbol, so a source
    that reads "maximum temperature >= 37°C" is extracted as "370 C". One Surat
    page alone yields 370, 520, 410, 510, 330, 400, 270, 320 and 430 -- every
    one a temperature with its sign merged into the digits. Without recovery,
    numeric containment rejects a correct answer citing "37 C" because the
    evidence appears to contain 370 instead.

    Recovery is deliberately narrow: a value is only reinterpreted when it is
    followed by a C, is at least 100 (so a genuine "40C" is never rewritten to
    4), and divides by ten into a plausible temperature. It only ever *adds*
    candidate readings on the evidence side, never on the claim side, so it
    cannot let a fabricated number pass as supported unless the evidence really
    does contain those digits next to a degree unit.
    """
    out = numbers_in(text)
    for match in _DEGREE_MERGED_RE.finditer(text):
        raw = match.group(1)
        try:
            value = float(raw)
        except ValueError:
            continue
        if value >= 100 and value % 10 == 0:
            recovered = value / 10.0
            if 0 <= recovered <= 100:
                out.add(f"{recovered:g}")
    return out


def check_numbers(claim: str, evidence_texts: Sequence[str]) -> list[str]:
    """Return numbers asserted in the claim that appear in no cited chunk.

    Years and small ordinals are excluded: they are usually restatements of the
    question or list markers rather than substantive assertions, and flagging
    them buries the thresholds this check exists to catch.
    """
    cited = set()
    for text in evidence_texts:
        cited |= degree_recovered_numbers(text)
    missing = []
    for number in numbers_in(claim):
        value = float(number)
        if 1900 <= value <= 2100 and value.is_integer():
            continue
        if value < 2:
            continue
        if number not in cited:
            missing.append(number)
    return sorted(missing)


_EMBEDDER_CACHE: dict[str, Any] = {}


def _semantic_similarity(claim: str, evidence_texts: Sequence[str], cfg: Config) -> float:
    """Best cosine similarity between the claim and any cited chunk.

    Reuses the index embedding model so the notion of similarity here is the
    same one retrieval used. Returns 0.0 if the encoder cannot be loaded, which
    degrades verification to lexical-only rather than failing the request.
    """
    if not evidence_texts:
        return 0.0
    model_name = str(cfg.require("index.embedding_model"))
    if model_name not in _EMBEDDER_CACHE:
        try:
            from sentence_transformers import SentenceTransformer
            _EMBEDDER_CACHE[model_name] = SentenceTransformer(
                model_name, device=str(cfg.get("index.embedding_device", "cpu")))
        except Exception as exc:  # noqa: BLE001 - verification degrades, never crashes
            log.warning("semantic verification unavailable; using lexical only",
                        extra={"model": model_name, "error": str(exc)})
            _EMBEDDER_CACHE[model_name] = None
    embedder = _EMBEDDER_CACHE[model_name]
    if embedder is None:
        return 0.0

    vectors = embedder.encode([claim, *evidence_texts], normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)
    claim_vec, evidence_vecs = vectors[0], vectors[1:]
    return float(np.max(evidence_vecs @ claim_vec))


def verify_claim(claim: Claim, evidence: Sequence[Retrieved], cfg: Config) -> ClaimVerdict:
    """Verify one claim against the chunks it cites."""
    unresolved = [eid for eid in claim.evidence_ids if not 1 <= eid <= len(evidence)]
    resolved = [evidence[eid - 1] for eid in claim.evidence_ids if 1 <= eid <= len(evidence)]

    if not resolved:
        return ClaimVerdict(claim, False,
                            f"cites no resolvable evidence (ids {claim.evidence_ids})",
                            unresolved_ids=unresolved)

    texts = [r.chunk.text for r in resolved]
    lexical_scores = [lexical_overlap(claim.text, t) for t in texts]
    best_index = int(np.argmax(lexical_scores))
    best_lexical = float(lexical_scores[best_index])
    best_id = claim.evidence_ids[best_index] if best_index < len(claim.evidence_ids) else None

    min_lexical = float(cfg.get("verify.min_lexical_overlap", 0.18))
    min_semantic = float(cfg.get("verify.min_semantic_similarity", 0.55))

    semantic = 0.0
    if best_lexical < min_lexical:
        semantic = _semantic_similarity(claim.text, texts, cfg)

    missing_numbers = check_numbers(claim.text, texts)
    if missing_numbers:
        return ClaimVerdict(
            claim, False,
            f"asserts number(s) {', '.join(missing_numbers)} that appear in no cited evidence",
            best_lexical, semantic, unresolved, missing_numbers, best_id,
        )

    if best_lexical >= min_lexical or semantic >= min_semantic:
        return ClaimVerdict(claim, True, "supported", best_lexical, semantic,
                            unresolved, [], best_id)

    return ClaimVerdict(
        claim, False,
        f"insufficient overlap with cited evidence (lexical {best_lexical:.2f} < {min_lexical}, "
        f"semantic {semantic:.2f} < {min_semantic})",
        best_lexical, semantic, unresolved, [], best_id,
    )


def verify(answer: Answer, cfg: Config) -> Answer:
    """Verify every claim, then strip or abstain per configuration.

    Returns the answer with its ``verification`` field populated. When
    ``verify.enabled`` is false (Ablation 5) the answer passes through
    untouched, with the verification record noting that it was skipped, so the
    ablation table can distinguish "verification passed" from "not run".
    """
    if answer.abstained:
        answer.verification = {"enabled": bool(cfg.get("verify.enabled", True)),
                               "skipped": "already abstained"}
        return answer

    if not bool(cfg.get("verify.enabled", True)):
        answer.verification = {"enabled": False, "skipped": "verification disabled by config",
                               "claims_in": len(answer.claims)}
        return answer

    with StageTimer("verify", log, claims=len(answer.claims)) as t:
        verdicts = [verify_claim(c, answer.evidence, cfg) for c in answer.claims]
    answer.timings_ms["verify"] = t["elapsed_ms"]

    supported = [v for v in verdicts if v.supported]
    unsupported = [v for v in verdicts if not v.supported]

    record: dict[str, Any] = {
        "enabled": True,
        "claims_in": len(verdicts),
        "claims_supported": len(supported),
        "claims_unsupported": len(unsupported),
        "verdicts": [v.to_dict() for v in verdicts],
        "policy": str(cfg.get("verify.on_unsupported_claim", "strip")),
    }
    for v in unsupported:
        log.warning("unsupported claim", extra={"claim": v.claim.text[:120], "reason": v.reason})

    policy = str(cfg.get("verify.on_unsupported_claim", "strip"))
    min_supported = int(cfg.get("verify.min_supported_claims", 1))

    if unsupported and policy == "abstain":
        answer.verification = {**record, "action": "abstained"}
        answer.abstained = True
        answer.abstain_reason = AbstainReason.VERIFICATION_FAILED
        answer.reason = (f"{len(unsupported)} of {len(verdicts)} claims were not supported by "
                         f"their cited evidence: {unsupported[0].reason}")
        answer.answer, answer.claims, answer.citations = "", [], []
        return answer

    if unsupported:
        answer.claims = [v.claim for v in supported]
        answer.citations = resolve_citations(answer.claims, answer.evidence)
        answer.answer = _strip_unsupported_sentences(answer.answer, [v.claim for v in unsupported])
        record["action"] = "stripped"
    else:
        record["action"] = "passed"

    if len(answer.claims) < min_supported:
        answer.verification = {**record, "action": "abstained_after_stripping"}
        answer.abstained = True
        answer.abstain_reason = AbstainReason.VERIFICATION_FAILED
        answer.reason = (f"only {len(answer.claims)} claim(s) survived verification, below the "
                         f"minimum of {min_supported}")
        answer.answer, answer.claims, answer.citations = "", [], []
        return answer

    answer.verification = record
    return answer


def _strip_unsupported_sentences(answer_text: str, unsupported: Sequence[Claim]) -> str:
    """Remove sentences from the prose that correspond to unsupported claims.

    Sentence-level rather than exact-match removal: the answer prose is usually
    a paraphrase of the claims, not a concatenation of them, so an exact
    substring search would leave the offending statement in place. A sentence
    is dropped when it overlaps an unsupported claim substantially more than
    any surviving text would justify.
    """
    if not unsupported:
        return answer_text
    sentences = re.split(r"(?<=[.!?])\s+", answer_text.strip())
    kept = []
    for sentence in sentences:
        if not sentence.strip():
            continue
        drop = any(lexical_overlap(claim.text, sentence) >= 0.6 or
                   lexical_overlap(sentence, claim.text) >= 0.6
                   for claim in unsupported)
        if not drop:
            kept.append(sentence)
    return " ".join(kept).strip()
