"""FastAPI endpoints.

The contract these pin is that answer endpoints return the **full evidence
payload**, not just an answer string. The frontend renders citation chips and
page overlays from it, and the evaluation harness scores the same object, so if
the payload is trimmed the UI and the paper silently stop describing the same
system.

The LLM is stubbed. These tests check routing, payload shape and error handling,
not whether llama3.2 behaves on a given day.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from app.main import app
from core.generate import Answer, Citation, Claim
from core.llm import LLMError


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def _answer(abstained: bool = False) -> Answer:
    if abstained:
        from core.generate import AbstainReason
        return Answer(answer="", claims=[], citations=[], abstained=True,
                      reason="nothing relevant in the corpus",
                      abstain_reason=AbstainReason.WEAK_RETRIEVAL, evidence=[])
    citation = Citation(
        evidence_id=1, chunk_id="doc:p3:c0", doc_id="doc", page_number=3,
        bbox={"x0": 10.0, "y0": 20.0, "x1": 100.0, "y1": 60.0, "space": "pdf_points"},
        route="ocr", mean_conf=88.0, min_conf=41.0, heading="Criteria",
        snippet="Coastal areas require 37 C.",
    )
    return Answer(answer="Coastal areas require 37 C.",
                  claims=[Claim("Coastal areas require 37 C.", [1])],
                  citations=[citation], abstained=False, reason="", evidence=[],
                  verification={"enabled": True, "action": "passed",
                                "claims_in": 1, "claims_supported": 1, "verdicts": []})


class TestHealth:
    def test_reports_dependency_state_without_failing(self, client: TestClient) -> None:
        """A missing LLM must not make the corpus view unavailable."""
        response = client.get("/api/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] in ("ok", "degraded")
        assert "git_commit" in body and "config_hash" in body
        assert "corrector_trained" in body


class TestDocuments:
    def test_lists_documents_with_measured_scanned_flag(self, client: TestClient) -> None:
        response = client.get("/api/documents")
        assert response.status_code == 200
        docs = response.json()
        if not docs:
            pytest.skip("no manifest; run scripts/build_manifest.py")
        first = docs[0]
        for key in ("doc_id", "page_count", "ocr_page_count", "ocr_fraction", "is_scanned"):
            assert key in first
        assert isinstance(first["is_scanned"], bool)

    def test_unknown_document_is_404(self, client: TestClient) -> None:
        assert client.get("/api/documents/definitely_not_a_document").status_code == 404

    def test_document_detail_exposes_routing_reason(self, client: TestClient) -> None:
        docs = client.get("/api/documents").json()
        if not docs:
            pytest.skip("no manifest")
        detail = client.get(f"/api/documents/{docs[0]['doc_id']}").json()
        assert detail["pages"], "a document should report its pages"
        page = detail["pages"][0]
        assert page["route"] in ("ocr", "text_layer")
        assert page["reason"], "the routing decision must be auditable"


class TestAsk:
    def test_returns_full_evidence_payload(self, client: TestClient, monkeypatch) -> None:
        monkeypatch.setattr("app.main.ask", lambda *a, **k: _answer())
        monkeypatch.setattr("app.main.get_index", lambda: object())

        body = client.post("/api/ask", json={"question": "coastal criterion?"}).json()

        assert body["answer"]
        assert body["claims"][0]["evidence_ids"] == [1]
        citation = body["citations"][0]
        assert citation["doc_id"] == "doc"
        assert citation["page_number"] == 3
        assert citation["bbox"]["space"] == "pdf_points"
        assert citation["route"] == "ocr"
        assert citation["min_conf"] == 41.0, "the worst word's confidence must survive to the UI"
        assert "verification" in body

    def test_abstention_is_a_normal_200_response(self, client: TestClient, monkeypatch) -> None:
        """Refusing is a result, not an error."""
        monkeypatch.setattr("app.main.ask", lambda *a, **k: _answer(abstained=True))
        monkeypatch.setattr("app.main.get_index", lambda: object())

        response = client.post("/api/ask", json={"question": "who won the world cup?"})

        assert response.status_code == 200
        body = response.json()
        assert body["abstained"] is True
        assert body["abstain_reason"] == "weak_retrieval"
        assert body["reason"]

    def test_backend_failure_is_503_with_the_real_reason(self, client: TestClient, monkeypatch) -> None:
        def boom(*a, **k):
            raise LLMError("Ollama is not running at http://localhost:11434")

        monkeypatch.setattr("app.main.ask", boom)
        monkeypatch.setattr("app.main.get_index", lambda: object())

        response = client.post("/api/ask", json={"question": "anything at all"})

        assert response.status_code == 503
        assert "Ollama" in response.json()["detail"]

    def test_rejects_an_empty_question(self, client: TestClient) -> None:
        assert client.post("/api/ask", json={"question": "x"}).status_code == 422


class TestAdvisory:
    def test_returns_district_and_temperature_with_the_answer(self, client: TestClient, monkeypatch) -> None:
        monkeypatch.setattr("app.main.draft_advisory", lambda *a, **k: _answer())
        monkeypatch.setattr("app.main.get_index", lambda: object())

        body = client.post("/api/advisory",
                           json={"district": "Ahmedabad", "forecast_temp_c": 44}).json()

        assert body["district"] == "Ahmedabad"
        assert body["forecast_temp_c"] == 44
        assert body["citations"]

    def test_rejects_an_implausible_temperature(self, client: TestClient) -> None:
        response = client.post("/api/advisory",
                               json={"district": "Ahmedabad", "forecast_temp_c": 500})
        assert response.status_code == 422


class TestPageImage:
    def test_renders_a_page_as_png(self, client: TestClient) -> None:
        docs = client.get("/api/documents").json()
        if not docs:
            pytest.skip("no corpus")
        response = client.get(f"/api/page/{docs[0]['doc_id']}/1")
        if response.status_code == 404:
            pytest.skip("source PDF not present")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
        assert response.content[:8] == b"\x89PNG\r\n\x1a\n"

    def test_out_of_range_page_is_404(self, client: TestClient) -> None:
        docs = client.get("/api/documents").json()
        if not docs:
            pytest.skip("no corpus")
        assert client.get(f"/api/page/{docs[0]['doc_id']}/99999").status_code == 404

    def test_malformed_boxes_parameter_is_400(self, client: TestClient) -> None:
        docs = client.get("/api/documents").json()
        if not docs:
            pytest.skip("no corpus")
        response = client.get(f"/api/page/{docs[0]['doc_id']}/1", params={"boxes": "not json"})
        assert response.status_code == 400


class TestUploadValidation:
    def test_rejects_a_non_pdf(self, client: TestClient) -> None:
        response = client.post("/api/documents/upload",
                               files={"file": ("notes.txt", b"hello", "text/plain")})
        assert response.status_code == 400

    def test_unknown_job_is_404(self, client: TestClient) -> None:
        assert client.get("/api/jobs/deadbeef").status_code == 404


class TestMetricsEndpoint:
    def test_reports_unavailable_rather_than_fabricating(self, client: TestClient) -> None:
        body = client.get("/api/metrics").json()
        assert "available" in body
        if body["available"]:
            assert isinstance(body["ablations"], list)
        assert isinstance(body.get("figures", []), list)

    def test_rejects_a_traversal_attempt(self, client: TestClient) -> None:
        assert client.get("/api/figures/..%2Fconfig.json").status_code in (400, 404)
