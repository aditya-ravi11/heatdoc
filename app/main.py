"""FastAPI backend for HeatDoc.

Every answer endpoint returns the **full evidence payload**, not just the answer
string: the retrieved chunks with their scores, the resolved citations with page
numbers and bounding boxes, and the verification trail. The frontend needs all
of it to render a citation chip that opens the source page with the cited region
boxed, and the payload is the same object the evaluation harness scores, so what
the UI shows and what the paper measures cannot drift apart.

Page images are rendered on demand at ``ingest.view_dpi`` rather than the 300
DPI used for OCR. The boxes stored in ``data/processed/`` are in PDF points, so
they map to any render resolution through :class:`~core.schemas.PageTransform`
-- which is the payoff for having normalised coordinates back in stage 1.

Long-running work (ingesting an uploaded PDF) runs in a background task with a
status endpoint to poll, because a scanned 60-page document takes minutes and an
HTTP request should not hold that open.
"""

from __future__ import annotations

import io
import json
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import core  # noqa: F401  -- pins OpenMP before torch/faiss load

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from core.advisory import ask, draft_advisory
from core.config import Config, git_commit, set_global_seeds
from core.index import LoadedIndex, load_index
from core.llm import LLMError, get_backend
from core.logging_utils import get_logger, setup_logging
from core.schemas import BBox, CoordSpace

log = get_logger(__name__)

cfg = Config.load()
setup_logging(level=cfg.get("logging.level", "INFO"), as_json=cfg.get("logging.json", True),
              log_file=cfg.get("logging.file", None))
set_global_seeds(int(cfg.get("seed", 42)))

app = FastAPI(
    title="HeatDoc",
    description="OCR-aware retrieval over Indian heatwave and disaster management documents",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# The index is loaded once and shared. Reloading per request would add the
# embedder and cross-encoder load to every call.
_index: LoadedIndex | None = None
_index_lock = threading.Lock()


def get_index() -> LoadedIndex:
    """Return the shared index, loading it on first use.

    Raises:
        HTTPException: 503 with the build command, when the index is absent.
    """
    global _index
    with _index_lock:
        if _index is None:
            try:
                _index = load_index(cfg)
            except (FileNotFoundError, RuntimeError) as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _index


def invalidate_index() -> None:
    """Drop the cached index after ingestion changes the corpus."""
    global _index
    with _index_lock:
        _index = None


# --------------------------------------------------------------------------
# Ingestion jobs
# --------------------------------------------------------------------------

@dataclass
class IngestJob:
    """State of one background ingestion."""

    job_id: str
    doc_id: str
    filename: str
    status: Literal["queued", "running", "done", "failed"] = "queued"
    stage: str = "queued"
    pages_total: int | None = None
    pages_done: int = 0
    ocr_pages: int = 0
    error: str | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-safe dict."""
        return {
            "job_id": self.job_id, "doc_id": self.doc_id, "filename": self.filename,
            "status": self.status, "stage": self.stage,
            "pages_total": self.pages_total, "pages_done": self.pages_done,
            "ocr_pages": self.ocr_pages, "error": self.error,
            "elapsed_s": round((self.finished_at or time.time()) - self.started_at, 1),
        }


_jobs: dict[str, IngestJob] = {}


def _run_ingest(job: IngestJob, pdf_path: Path) -> None:
    """Ingest, chunk and re-index one uploaded document."""
    from core.chunk import chunk_document
    from core.index import build_index
    from core.ingest import ingest_document
    from core.store import iter_docs, save_doc

    try:
        job.status, job.stage = "running", "ingesting"
        doc = ingest_document(pdf_path, cfg, doc_id=job.doc_id)
        job.pages_total = doc.page_count
        job.pages_done = doc.page_count
        job.ocr_pages = doc.ocr_page_count
        save_doc(doc, cfg)

        job.stage = "indexing"
        chunks = []
        for existing in iter_docs(cfg):
            chunks.extend(chunk_document(existing, cfg))
        build_index(chunks, cfg)
        invalidate_index()

        job.stage, job.status = "complete", "done"
        job.finished_at = time.time()
        log.info("upload ingested", extra=job.to_dict())
    except Exception as exc:  # noqa: BLE001 - surfaced to the client via job status
        job.status, job.stage = "failed", "error"
        job.error = str(exc)
        job.finished_at = time.time()
        log.error("upload ingestion failed", extra={"job": job.job_id, "error": str(exc)})


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------

class AskRequest(BaseModel):
    """Body of a question request."""
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int | None = Field(None, ge=1, le=50)
    verify: bool | None = None


class AdvisoryRequest(BaseModel):
    """Body of an advisory request."""
    district: str = Field(..., min_length=2, max_length=120)
    forecast_temp_c: float = Field(..., ge=-20.0, le=60.0)


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------

@app.get("/api/health")
def health() -> dict[str, Any]:
    """Liveness, plus whether each dependency is actually usable.

    Reports rather than raises: the frontend shows which parts are degraded, and
    a missing LLM should not make the corpus view unavailable.
    """
    from core.correct import weights_available

    out: dict[str, Any] = {
        "status": "ok",
        "git_commit": git_commit(short=True),
        "config_hash": cfg.config_hash,
        "llm_backend": cfg.get("llm.backend"),
        "corrector_trained": weights_available(cfg),
    }
    try:
        out["index_chunks"] = len(get_index())
    except HTTPException as exc:
        out["status"] = "degraded"
        out["index_error"] = exc.detail
    try:
        out["llm"] = get_backend(cfg).health()
    except LLMError as exc:
        out["status"] = "degraded"
        out["llm_error"] = str(exc).splitlines()[0]
    return out


@app.get("/api/documents")
def list_documents() -> list[dict[str, Any]]:
    """The corpus, with the measured scanned/born-digital flag per document."""
    import csv

    manifest = cfg.path("paths.manifest")
    if not manifest.exists():
        return []
    with manifest.open(newline="") as fh:
        rows = list(csv.DictReader(fh))

    out = []
    for r in rows:
        pages = int(r.get("page_count") or 0)
        ocr = int(r.get("ocr_page_count") or 0)
        out.append({
            "doc_id": r["doc_id"], "title": r.get("title"),
            "issuing_body": r.get("issuing_body"), "year": r.get("year"),
            "page_count": pages, "ocr_page_count": ocr,
            "ocr_fraction": round(ocr / pages, 3) if pages else 0.0,
            "is_scanned": str(r.get("is_scanned", "")).lower() == "true",
            "mean_ocr_conf": float(r["mean_ocr_conf"]) if r.get("mean_ocr_conf") else None,
            "source_url": r.get("source_url"),
        })
    return sorted(out, key=lambda d: d["doc_id"])


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: str) -> dict[str, Any]:
    """Per-page routing and confidence for one document."""
    from core.store import load_doc

    doc = load_doc(cfg, doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"unknown document: {doc_id}")
    return {
        "doc_id": doc.doc_id, "title": doc.title,
        "page_count": doc.page_count, "ocr_page_count": doc.ocr_page_count,
        "is_scanned": doc.is_scanned,
        "pages": [{
            "page_number": p.page_number,
            "route": p.routing.route.value,
            "reason": p.routing.reason,
            "chars_per_sq_inch": round(p.routing.chars_per_sq_inch, 2),
            "mean_conf": round(p.mean_conf, 1),
            "blocks": len(p.blocks),
            "deskew_angle_deg": round(p.transform.deskew_angle_deg, 3) if p.transform else 0.0,
        } for p in doc.pages],
    }


@app.post("/api/documents/upload", status_code=202)
def upload_document(background: BackgroundTasks, file: UploadFile = File(...)) -> dict[str, Any]:
    """Accept a PDF and ingest it in the background.

    Returns 202 with a ``job_id`` to poll. A scanned 60-page document takes
    minutes to OCR, which is far too long to hold a request open.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="only .pdf files are accepted")

    doc_id = Path(file.filename).stem.replace(" ", "_").lower()
    raw_dir = cfg.path("paths.raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    destination = raw_dir / f"{doc_id}.pdf"
    if destination.exists():
        raise HTTPException(status_code=409, detail=f"document {doc_id!r} already exists")

    with destination.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    header = destination.open("rb").read(4)
    if header != b"%PDF":
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="uploaded file is not a PDF")

    job = IngestJob(job_id=uuid.uuid4().hex[:12], doc_id=doc_id, filename=file.filename)
    _jobs[job.job_id] = job
    background.add_task(_run_ingest, job, destination)
    log.info("upload accepted", extra={"doc_id": doc_id, "job_id": job.job_id})
    return job.to_dict()


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict[str, Any]:
    """Poll an ingestion job."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown job: {job_id}")
    return job.to_dict()


@app.get("/api/jobs")
def list_jobs() -> list[dict[str, Any]]:
    """Every ingestion job this process has seen, newest first."""
    return [j.to_dict() for j in sorted(_jobs.values(), key=lambda j: -j.started_at)]


@app.post("/api/ask")
def ask_question(request: AskRequest) -> dict[str, Any]:
    """Answer a question, returning the full evidence and verification payload."""
    index = get_index()
    active = cfg
    if request.verify is not None:
        active = active.with_override("verify.enabled", request.verify)
        active = active.with_override("verify.abstain.enabled", request.verify)
    try:
        answer = ask(request.question, active, index=index, top_k=request.top_k)
    except LLMError as exc:
        # Never silently degrade to a hosted backend; say what broke.
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"question": request.question, **answer.to_dict()}


@app.post("/api/advisory")
def advisory(request: AdvisoryRequest) -> dict[str, Any]:
    """Draft a public heat advisory grounded in retrieved plan thresholds."""
    index = get_index()
    try:
        answer = draft_advisory(request.district, request.forecast_temp_c, cfg, index=index)
    except LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "district": request.district,
        "forecast_temp_c": request.forecast_temp_c,
        **answer.to_dict(),
    }


@app.get("/api/page/{doc_id}/{page_number}")
def page_image(
    doc_id: str,
    page_number: int,
    boxes: str | None = Query(None, description="JSON list of PDF-point boxes to draw"),
    highlight: str | None = Query(None, description="Comma-separated chunk ids to highlight"),
    dpi: float | None = Query(None, ge=50, le=400),
) -> Response:
    """Render a page as PNG, optionally with citation regions boxed.

    Boxes arrive in PDF points -- the space everything is persisted in -- and are
    mapped into render pixels here, so the same citation renders correctly at
    any DPI.
    """
    import pymupdf
    from PIL import Image, ImageDraw

    from core.store import load_doc

    doc_record = load_doc(cfg, doc_id)
    if doc_record is None:
        raise HTTPException(status_code=404, detail=f"unknown document: {doc_id}")
    if not 1 <= page_number <= doc_record.page_count:
        raise HTTPException(status_code=404,
                            detail=f"page {page_number} out of range (1..{doc_record.page_count})")

    pdf_path = cfg.path("paths.raw") / f"{doc_id}.pdf"
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail=f"source PDF missing: {pdf_path.name}")

    render_dpi = float(dpi or cfg.get("ingest.view_dpi", 150))
    with pymupdf.open(pdf_path) as pdf:
        pixmap = pdf[page_number - 1].get_pixmap(dpi=int(render_dpi))
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)

    to_draw: list[BBox] = []
    if boxes:
        try:
            for raw in json.loads(boxes):
                to_draw.append(BBox.from_dict(raw))
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=f"bad boxes parameter: {exc}") from exc
    if highlight:
        wanted = {h.strip() for h in highlight.split(",") if h.strip()}
        index = get_index()
        for chunk in index.chunks:
            if chunk.chunk_id in wanted and chunk.page_number == page_number:
                to_draw.append(chunk.bbox)

    if to_draw:
        scale = render_dpi / 72.0
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        painter = ImageDraw.Draw(overlay)
        for box in to_draw:
            rect = [box.x0 * scale, box.y0 * scale, box.x1 * scale, box.y1 * scale]
            painter.rectangle(rect, fill=(255, 214, 0, 60), outline=(217, 119, 6, 255), width=3)
        image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return Response(content=buffer.getvalue(), media_type="image/png",
                    headers={"Cache-Control": "public, max-age=3600"})


@app.get("/api/metrics")
def metrics() -> dict[str, Any]:
    """Serve the evaluation results for the dashboard.

    Returns ``available: false`` rather than fabricating rows when the harness
    has not been run.
    """
    import csv

    results = cfg.path("paths.results")
    out: dict[str, Any] = {"available": False}

    ablations_path = results / "ablations.csv"
    if ablations_path.exists():
        with ablations_path.open(newline="") as fh:
            out["ablations"] = list(csv.DictReader(fh))
        out["available"] = True

    metrics_path = results / "metrics.csv"
    if metrics_path.exists():
        with metrics_path.open(newline="") as fh:
            out["per_item"] = list(csv.DictReader(fh))

    for name in ("ocr_metrics.json", "run_card.json"):
        path = results / name
        if path.exists():
            out[name.replace(".json", "")] = json.loads(path.read_text())

    figures_dir = results / "figures"
    out["figures"] = sorted(p.name for p in figures_dir.glob("*.png")) if figures_dir.is_dir() else []
    return out


@app.get("/api/figures/{name}")
def figure(name: str) -> Response:
    """Serve one generated figure."""
    if "/" in name or ".." in name or not name.endswith(".png"):
        raise HTTPException(status_code=400, detail="bad figure name")
    path = cfg.path("paths.results") / "figures" / name
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"no such figure: {name}")
    return Response(content=path.read_bytes(), media_type="image/png")
