"""Schema validation, citation resolution, and abstention gating.

These run without an LLM: the model is replaced by a stub that returns a fixed
string. That keeps the suite fast and deterministic, and it tests the part that
actually enforces the citation contract -- validation and resolution -- rather
than testing whether llama3.2 happens to behave on a given day.
"""

from __future__ import annotations

import json

import pytest

from core.chunk import Chunk
from core.config import Config
from core.generate import (
    repair_question_echo,
    AbstainReason, Claim, format_evidence, generate, is_question_echo,
    resolve_citations, should_abstain_early, validate_schema,
)
from core.llm import LLMBackend, LLMError, LLMResponse, extract_json
from core.retrieve import Retrieved
from core.schemas import BBox, CoordSpace, Route


def _chunk(cid: str, text: str, conf: float = 95.0, route: Route = Route.OCR) -> Chunk:
    return Chunk(
        chunk_id=cid, doc_id="doc", page_number=3, text=text, raw_text=text,
        bbox=BBox(10, 20, 100, 60, CoordSpace.PDF_POINTS), route=route,
        mean_conf=conf, min_conf=conf, heading=None, block_ids=[0],
        token_count=len(text.split()),
    )


def _result(cid: str, text: str, score: float = 5.0, conf: float = 95.0,
            similarity: float = 0.8) -> Retrieved:
    return Retrieved(chunk=_chunk(cid, text, conf), row_id=int(cid[-1]), score=score,
                     corpus_similarity=similarity)


class StubBackend(LLMBackend):
    """Returns canned responses in order, recording the prompts it received."""

    name = "stub"

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    def complete(self, prompt: str, *, system=None, json_mode: bool = False) -> LLMResponse:
        self.prompts.append(prompt)
        text = self.responses.pop(0) if self.responses else "{}"
        return LLMResponse(text=text, backend=self.name, model="stub", latency_ms=1.0)

    def health(self):
        return {"backend": self.name}


class FailingBackend(LLMBackend):
    name = "failing"

    def complete(self, prompt: str, *, system=None, json_mode: bool = False) -> LLMResponse:
        raise LLMError("backend is down")

    def health(self):
        raise LLMError("backend is down")


class TestExtractJson:
    def test_plain_object(self) -> None:
        assert extract_json('{"a": 1}') == {"a": 1}

    def test_fenced_block(self) -> None:
        assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}

    def test_object_wrapped_in_prose(self) -> None:
        assert extract_json('Sure! Here is the answer:\n{"a": 1}\nHope that helps.') == {"a": 1}

    def test_braces_inside_strings_do_not_confuse_the_scan(self) -> None:
        assert extract_json('{"a": "a } brace", "b": 2}') == {"a": "a } brace", "b": 2}

    def test_raises_when_absent(self) -> None:
        with pytest.raises(ValueError):
            extract_json("no json at all")


class TestValidateSchema:
    def _valid(self) -> dict:
        return {"answer": "Coastal threshold is 37 C.", "abstained": False, "reason": "",
                "claims": [{"text": "Coastal threshold is 37 C.", "evidence_ids": [1]}]}

    def test_accepts_a_well_formed_answer(self) -> None:
        ok, err = validate_schema(self._valid(), 3)
        assert ok, err

    def test_accepts_an_abstention_with_no_claims(self) -> None:
        ok, err = validate_schema({"answer": "", "abstained": True, "reason": "not covered",
                                   "claims": []}, 3)
        assert ok, err

    @pytest.mark.parametrize("missing", ["answer", "claims", "abstained"])
    def test_rejects_missing_keys(self, missing: str) -> None:
        payload = self._valid()
        del payload[missing]
        ok, err = validate_schema(payload, 3)
        assert not ok and missing in err

    def test_rejects_uncited_claim(self) -> None:
        payload = self._valid()
        payload["claims"][0]["evidence_ids"] = []
        ok, err = validate_schema(payload, 3)
        assert not ok and "at least one evidence id" in err

    def test_rejects_out_of_range_evidence_id(self) -> None:
        """A citation that resolves to nothing is the core failure to block."""
        payload = self._valid()
        payload["claims"][0]["evidence_ids"] = [9]
        ok, err = validate_schema(payload, 3)
        assert not ok and "only ids 1..3" in err

    def test_rejects_answer_with_no_claims(self) -> None:
        payload = self._valid()
        payload["claims"] = []
        ok, err = validate_schema(payload, 3)
        assert not ok

    def test_rejects_string_abstained(self) -> None:
        payload = self._valid()
        payload["abstained"] = "false"
        ok, err = validate_schema(payload, 3)
        assert not ok

    def test_rejects_question_echo_when_question_given(self) -> None:
        payload = self._valid()
        question = "What is the coastal heat wave criterion?"
        payload["claims"][0]["text"] = question
        ok, err = validate_schema(payload, 3, question=question)
        assert not ok and "restates the question" in err

    def test_allows_echo_check_to_be_skipped(self) -> None:
        payload = self._valid()
        payload["claims"][0]["text"] = "What is the coastal heat wave criterion?"
        ok, _ = validate_schema(payload, 3)
        assert ok


class TestQuestionEcho:
    def test_detects_verbatim_question(self) -> None:
        q = "What is the heat wave criterion for coastal areas?"
        assert is_question_echo(q, q)

    def test_detects_any_trailing_question_mark(self) -> None:
        assert is_question_echo("Is the threshold 37 degrees?", "What is the threshold?")

    def test_accepts_a_real_statement(self) -> None:
        assert not is_question_echo("The coastal threshold is 37 degrees.",
                                    "What is the heat wave criterion for coastal areas?")


class TestCitationResolution:
    def test_resolves_ids_to_chunk_provenance(self) -> None:
        results = [_result("c1", "first"), _result("c2", "second")]
        citations = resolve_citations([Claim("x", [2])], results)

        assert len(citations) == 1
        assert citations[0].evidence_id == 2
        assert citations[0].chunk_id == "c2"
        assert citations[0].page_number == 3
        assert citations[0].bbox["space"] == "pdf_points"

    def test_deduplicates_across_claims_preserving_order(self) -> None:
        results = [_result("c1", "a"), _result("c2", "b"), _result("c3", "c")]
        citations = resolve_citations([Claim("x", [2, 1]), Claim("y", [1, 3])], results)

        assert [c.evidence_id for c in citations] == [2, 1, 3]

    def test_ignores_unresolvable_ids(self) -> None:
        results = [_result("c1", "a")]
        assert resolve_citations([Claim("x", [99])], results) == []


class TestEarlyAbstention:
    def test_abstains_on_empty_retrieval(self, cfg: Config) -> None:
        abstain, code, _ = should_abstain_early([], cfg)
        assert abstain and code is AbstainReason.NO_EVIDENCE

    def test_abstains_below_similarity_floor(self, cfg: Config) -> None:
        floor = float(cfg.get("verify.abstain.min_top_similarity"))
        results = [_result("c1", "text", similarity=floor - 0.1)]
        abstain, code, why = should_abstain_early(results, cfg)
        assert abstain and code is AbstainReason.WEAK_RETRIEVAL
        assert "similarity" in why

    def test_answers_above_similarity_floor(self, cfg: Config) -> None:
        floor = float(cfg.get("verify.abstain.min_top_similarity"))
        results = [_result("c1", "text", similarity=floor + 0.1)]
        abstain, _, _ = should_abstain_early(results, cfg)
        assert not abstain

    def test_abstains_on_low_ocr_confidence(self, cfg: Config) -> None:
        floor = float(cfg.get("verify.abstain.min_evidence_mean_conf"))
        results = [_result("c1", "garbled", conf=floor - 20, similarity=0.9)]
        abstain, code, _ = should_abstain_early(results, cfg)
        assert abstain and code is AbstainReason.LOW_OCR_CONFIDENCE

    def test_gates_disable_together_for_ablation_five(self, cfg: Config) -> None:
        cfg = cfg.with_override("verify.abstain.enabled", False)
        results = [_result("c1", "garbled", conf=5.0, similarity=0.01)]
        abstain, _, _ = should_abstain_early(results, cfg)
        assert not abstain


class TestGenerate:
    def _evidence(self) -> list[Retrieved]:
        return [_result("c1", "Coastal areas: departure of 4.5 C with max at or above 37 C."),
                _result("c2", "Plains: heat wave at 40 C.")]

    def test_returns_cited_answer(self, cfg: Config) -> None:
        backend = StubBackend([json.dumps({
            "answer": "Coastal areas need 37 C.", "abstained": False, "reason": "",
            "claims": [{"text": "Coastal areas need 37 C.", "evidence_ids": [1]}]})])
        answer = generate("What is the coastal criterion?", self._evidence(), cfg, backend=backend)

        assert not answer.abstained
        assert len(answer.claims) == 1
        assert [c.evidence_id for c in answer.citations] == [1]

    def test_retries_once_on_invalid_schema_then_succeeds(self, cfg: Config) -> None:
        backend = StubBackend([
            "not json at all",
            json.dumps({"answer": "Coastal areas need 37 C.", "abstained": False, "reason": "",
                        "claims": [{"text": "Coastal areas need 37 C.", "evidence_ids": [1]}]}),
        ])
        answer = generate("What is the coastal criterion?", self._evidence(), cfg, backend=backend)

        assert not answer.abstained
        assert answer.schema_retries == 1
        assert "rejected" in backend.prompts[1], "retry prompt must state what was wrong"

    def test_abstains_when_schema_never_validates(self, cfg: Config) -> None:
        backend = StubBackend(["garbage", "still garbage"])
        answer = generate("q", self._evidence(), cfg, backend=backend)

        assert answer.abstained
        assert answer.abstain_reason is AbstainReason.SCHEMA_INVALID

    def test_propagates_model_abstention(self, cfg: Config) -> None:
        backend = StubBackend([json.dumps(
            {"answer": "", "abstained": True, "reason": "evidence does not cover this",
             "claims": []})])
        answer = generate("q", self._evidence(), cfg, backend=backend)

        assert answer.abstained
        assert answer.abstain_reason is AbstainReason.MODEL_ABSTAINED
        assert "does not cover" in answer.reason

    def test_backend_failure_becomes_abstention_not_a_crash(self, cfg: Config) -> None:
        """A sweep must survive a dead backend without inventing an answer."""
        answer = generate("q", self._evidence(), cfg, backend=FailingBackend())

        assert answer.abstained
        assert answer.abstain_reason is AbstainReason.BACKEND_ERROR

    def test_never_falls_back_to_another_backend(self, cfg: Config) -> None:
        answer = generate("q", self._evidence(), cfg, backend=FailingBackend())
        assert answer.llm is None, "a failed local call must not be silently reissued elsewhere"


class TestFormatEvidence:
    def test_numbers_evidence_from_one(self, cfg: Config) -> None:
        block = format_evidence([_result("c1", "alpha"), _result("c2", "beta")], cfg)
        assert block.startswith("[1]") and "[2]" in block

    def test_marks_ocr_sourced_evidence(self, cfg: Config) -> None:
        """The prompt tells the model to distrust garbled scans; it needs the flag."""
        block = format_evidence([_result("c1", "alpha", conf=62.0)], cfg)
        assert "read by OCR" in block

    def test_truncates_overlong_evidence(self, cfg: Config) -> None:
        limit = int(cfg.get("generate.max_evidence_chars"))
        block = format_evidence([_result("c1", "x " * (limit * 2))], cfg)
        assert "[truncated]" in block


class TestQuestionEchoRepair:
    """Salvaging an echo-only failure instead of discarding a sound answer."""

    QUESTION = "What is the coastal heat wave criterion?"

    def _payload(self, claim_text: str, answer: str = "Coastal areas need 37 C.") -> dict:
        return {"answer": answer, "abstained": False, "reason": "",
                "claims": [{"text": claim_text, "evidence_ids": [1]}]}

    def test_replaces_an_echoed_claim_with_the_answer(self) -> None:
        repaired = repair_question_echo(self._payload(self.QUESTION), self.QUESTION)
        assert repaired is not None
        assert repaired["claims"][0]["text"] == "Coastal areas need 37 C."
        assert repaired["claims"][0]["evidence_ids"] == [1], "citations must be preserved"

    def test_leaves_a_good_claim_alone(self) -> None:
        repaired = repair_question_echo(self._payload("Coastal areas need 37 C."), self.QUESTION)
        assert repaired["claims"][0]["text"] == "Coastal areas need 37 C."

    def test_refuses_when_the_answer_is_also_an_echo(self) -> None:
        """Nothing usable to repair with; abstaining is correct."""
        assert repair_question_echo(
            self._payload(self.QUESTION, answer=self.QUESTION), self.QUESTION) is None

    def test_refuses_when_there_is_no_answer_text(self) -> None:
        assert repair_question_echo(self._payload(self.QUESTION, answer=""), self.QUESTION) is None

    def test_generate_salvages_instead_of_abstaining(self, cfg: Config) -> None:
        """The end-to-end behaviour that recovered 7 of 15 answerable questions."""
        echo = json.dumps({"answer": "Coastal areas need 37 C.", "abstained": False, "reason": "",
                           "claims": [{"text": self.QUESTION, "evidence_ids": [1]}]})
        backend = StubBackend([echo, echo])
        evidence = [_result("c1", "Coastal areas: max at or above 37 C.")]

        answer = generate(self.QUESTION, evidence, cfg, backend=backend)

        assert not answer.abstained, "an echo-only failure must not cost the whole answer"
        assert answer.claims[0].text == "Coastal areas need 37 C."
        assert [c.evidence_id for c in answer.citations] == [1]

    def test_still_abstains_when_nothing_is_salvageable(self, cfg: Config) -> None:
        backend = StubBackend(["garbage", "still garbage"])
        answer = generate(self.QUESTION, [_result("c1", "text")], cfg, backend=backend)

        assert answer.abstained
        assert answer.abstain_reason is AbstainReason.SCHEMA_INVALID
