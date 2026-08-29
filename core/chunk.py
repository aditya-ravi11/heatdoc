"""Stage 5: layout-aware chunking.

Fixed character windows are the obvious way to chunk and the wrong one here.
A heat action plan states its thresholds in short blocks — "Yellow alert: 40°C
to 42°C" — that a blind 500-character window will happily split down the
middle, leaving the number in one chunk and the alert level in another. Neither
half then answers "what temperature triggers a yellow alert in Bhubaneswar?".

So chunks are grown out of whole :class:`Block` objects, never sub-block text,
and a block is only split when it alone exceeds ``chunk.max_tokens``. The
heading that most recently preceded a chunk travels with it, because scanned
government PDFs routinely put the qualifying context ("Coastal districts") in a
heading several blocks above the number itself.

Every chunk carries the provenance the citation contract needs: which document
and page it came from, the union of its source boxes in ``PDF_POINTS``, the
OCR confidence of the text, and whether that text came off a text layer or out
of Tesseract. Retrieval gating and the confidence-vs-accuracy figure both read
these fields, so they are part of the schema rather than optional extras.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator

import numpy as np

from core.config import Config
from core.logging_utils import get_logger
from core.schemas import BBox, Block, CoordSpace, DocRecord, PageRecord, Route

log = get_logger(__name__)

# Rough token estimate. The retriever's tokenizer is not available at chunk
# time and loading one here would couple stage 5 to stage 6, so chunk sizes are
# approximated by whitespace tokens. bge-small's tokenizer runs ~1.3 subword
# tokens per whitespace token on this corpus, which the config's target of 425
# already accounts for.
_WORD_RE = re.compile(r"\S+")

_HEADING_TRAILING_PUNCT = re.compile(r"[\s:.\-–—]+$")


def count_tokens(text: str) -> int:
    """Whitespace token count, the unit ``chunk.*`` limits are expressed in."""
    return len(_WORD_RE.findall(text))


@dataclass
class Chunk:
    """A retrievable unit of text with the provenance needed to cite it.

    Attributes:
        chunk_id: Stable id, ``{doc_id}:p{page}:c{ordinal}``. Stable across
            re-indexing so gold-set entries can name a chunk directly.
        doc_id: Owning document.
        page_number: 1-based page this chunk's text came from. A chunk never
            spans pages; see :func:`chunk_page`.
        text: The chunk text, corrected where stage 4 rewrote a line.
        raw_text: The same text before OCR correction, kept side by side so the
            corrected-vs-raw retrieval ablation can index either one.
        bbox: Union of the source block boxes, in ``PDF_POINTS``. This is what
            the frontend draws.
        route: Whether this text came from a PDF text layer or from OCR.
        mean_conf: Mean OCR word confidence over the chunk, 100.0 for text-layer
            chunks.
        min_conf: Lowest single-word confidence in the chunk. A high mean can
            hide one badly-read number, which for a threshold lookup is exactly
            the failure that matters.
        heading: Nearest preceding heading on the page, if one was detected.
        block_ids: Source blocks, for debugging and for the citation viewer.
        token_count: Whitespace tokens in ``text``.
    """

    chunk_id: str
    doc_id: str
    page_number: int
    text: str
    raw_text: str
    bbox: BBox
    route: Route
    mean_conf: float
    min_conf: float
    heading: str | None
    block_ids: list[int]
    token_count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-safe dict."""
        return {
            "chunk_id": self.chunk_id, "doc_id": self.doc_id, "page_number": self.page_number,
            "text": self.text, "raw_text": self.raw_text, "bbox": self.bbox.to_dict(),
            "route": self.route.value, "mean_conf": self.mean_conf, "min_conf": self.min_conf,
            "heading": self.heading, "block_ids": self.block_ids, "token_count": self.token_count,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Chunk":
        """Rebuild from :meth:`to_dict` output."""
        return cls(
            chunk_id=d["chunk_id"], doc_id=d["doc_id"], page_number=d["page_number"],
            text=d["text"], raw_text=d["raw_text"], bbox=BBox.from_dict(d["bbox"]),
            route=Route(d["route"]), mean_conf=d["mean_conf"], min_conf=d["min_conf"],
            heading=d.get("heading"), block_ids=d.get("block_ids", []),
            token_count=d.get("token_count", count_tokens(d["text"])),
        )


def looks_like_heading(block: Block, cfg: Config) -> bool:
    """Decide whether a block acts as a section heading.

    ``core.ocr`` already sets :attr:`Block.is_heading` from font and geometry
    cues where it can. This adds a text-shape fallback for scanned pages, where
    no font information survives rasterisation: a short, single-line block that
    is title-cased, all-caps, or numbered like ``3.2 Key Strategies``.
    """
    if block.is_heading:
        return True
    if len(block.lines) != 1:
        return False
    text = block.lines[0].text.strip()
    if not text:
        return False
    words = text.split()
    if len(words) > int(cfg.get("chunk.heading_max_words", 14)):
        return False
    if text.endswith("."):
        return False
    if re.match(r"^\d+(\.\d+)*[\s.)]+\S", text):
        return True
    letters = [c for c in text if c.isalpha()]
    if letters and all(c.isupper() for c in letters):
        return True
    capitalised = sum(1 for w in words if w[:1].isupper())
    return len(words) >= 2 and capitalised / len(words) >= 0.75


def _clean_heading(text: str) -> str:
    return _HEADING_TRAILING_PUNCT.sub("", text.strip())


def line_text(line: Any, use_corrected: bool = True) -> str:
    """The text of a line, corrected or raw.

    Stage 4 stores both. Ablation 2 flips ``chunk.use_corrected_text`` to index
    the raw OCR instead, which isolates the correction model's effect on
    retrieval from its effect on CER.
    """
    if use_corrected and getattr(line, "corrected_text", None):
        return line.corrected_text
    return line.text


def _split_oversized_block(block: Block, max_tokens: int, use_corrected: bool = True) -> list[list[Any]]:
    """Split one over-long block into line groups that each fit ``max_tokens``.

    Only reached when a single block exceeds the cap on its own — typically a
    full-page table read as one Tesseract block. Splitting on line boundaries
    keeps table rows intact, which fixed-width splitting would not.
    """
    groups: list[list[Any]] = []
    current: list[Any] = []
    current_tokens = 0
    for line in block.lines:
        line_tokens = count_tokens(line_text(line, use_corrected))
        if current and current_tokens + line_tokens > max_tokens:
            groups.append(current)
            current, current_tokens = [], 0
        current.append(line)
        current_tokens += line_tokens
    if current:
        groups.append(current)
    return groups


def _lines_to_chunk(
    lines: list[Any],
    *,
    doc_id: str,
    page: PageRecord,
    ordinal: int,
    heading: str | None,
    block_ids: list[int],
    use_corrected: bool = True,
) -> Chunk | None:
    """Build a :class:`Chunk` from a list of :class:`Line` objects."""
    text = "\n".join(line_text(ln, use_corrected) for ln in lines).strip()
    if not text:
        return None
    raw_text = "\n".join(ln.text for ln in lines).strip()
    words = [w for ln in lines for w in ln.words]
    confs = [w.conf for w in words]
    boxes = [ln.bbox for ln in lines if ln.bbox is not None]
    bbox = BBox.union(boxes) if boxes else BBox(0.0, 0.0, page.width_pt, page.height_pt, CoordSpace.PDF_POINTS)

    body = f"{heading}\n\n{text}" if heading else text
    return Chunk(
        chunk_id=f"{doc_id}:p{page.page_number}:c{ordinal}",
        doc_id=doc_id,
        page_number=page.page_number,
        text=body,
        raw_text=raw_text,
        bbox=bbox,
        route=page.routing.route,
        mean_conf=float(np.mean(confs)) if confs else 100.0,
        min_conf=float(min(confs)) if confs else 100.0,
        heading=heading,
        block_ids=sorted(set(block_ids)),
        token_count=count_tokens(body),
    )


def chunk_page(doc_id: str, page: PageRecord, cfg: Config, start_ordinal: int = 0) -> list[Chunk]:
    """Chunk a single page.

    Chunks never span pages. That costs a little context at page boundaries but
    keeps the citation contract honest: a chunk maps to exactly one page image
    and one bounding box, so a citation chip can always be rendered.

    Args:
        start_ordinal: First ordinal to use for ``chunk_id``, so a caller
            numbering a whole document gets unique ids.

    Returns:
        Chunks in reading order. May be empty for a blank page.
    """
    target = int(cfg.get("chunk.target_tokens", 425))
    max_tokens = int(cfg.get("chunk.max_tokens", 500))
    min_tokens = int(cfg.get("chunk.min_tokens", 120))
    overlap_tokens = int(cfg.get("chunk.overlap_tokens", 60))
    detect_headings = bool(cfg.get("chunk.detect_headings", True))
    use_corrected = bool(cfg.get("chunk.use_corrected_text", True))

    chunks: list[Chunk] = []
    ordinal = start_ordinal
    heading: str | None = None
    pending_lines: list[Any] = []
    pending_blocks: list[int] = []
    pending_tokens = 0

    def flush() -> None:
        """Emit the pending lines as a chunk and reset the buffer."""
        nonlocal pending_lines, pending_blocks, pending_tokens, ordinal
        if not pending_lines:
            return
        chunk = _lines_to_chunk(
            pending_lines, doc_id=doc_id, page=page, ordinal=ordinal,
            heading=heading, block_ids=pending_blocks, use_corrected=use_corrected,
        )
        if chunk is not None:
            chunks.append(chunk)
            ordinal += 1
        pending_lines, pending_blocks, pending_tokens = [], [], 0

    for block in page.blocks:
        block_text = (block.corrected_or_raw_text if use_corrected else block.text).strip()
        if not block_text:
            continue

        if detect_headings and looks_like_heading(block, cfg):
            # A heading closes the section before it and titles the one after.
            flush()
            heading = _clean_heading(block_text)
            continue

        block_tokens = count_tokens(block_text)

        if block_tokens > max_tokens:
            flush()
            for group in _split_oversized_block(block, max_tokens, use_corrected):
                chunk = _lines_to_chunk(
                    group, doc_id=doc_id, page=page, ordinal=ordinal,
                    heading=heading, block_ids=[block.block_id], use_corrected=use_corrected,
                )
                if chunk is not None:
                    chunks.append(chunk)
                    ordinal += 1
            continue

        if pending_tokens and pending_tokens + block_tokens > target:
            tail = _overlap_lines(pending_lines, overlap_tokens, use_corrected) if overlap_tokens else []
            flush()
            pending_lines = list(tail)
            pending_blocks = sorted({ln.block_id for ln in tail})
            pending_tokens = sum(count_tokens(line_text(ln, use_corrected)) for ln in pending_lines)

        pending_lines.extend(block.lines)
        pending_blocks.append(block.block_id)
        pending_tokens += block_tokens

    flush()

    chunks = [c for c in chunks if is_meaningful(c)]
    return coalesce_runts(chunks, min_tokens=min_tokens, max_tokens=max_tokens)


def is_meaningful(chunk: Chunk) -> bool:
    """Reject chunks that cannot support a citation no matter what is asked.

    Page furniture — a bare folio number, a rule of dashes, a stray glyph left
    behind by thresholding — survives block detection but is pure noise in the
    index: it can never be evidence for a claim, and it dilutes both BM25 term
    statistics and the dense neighbourhood. The bar is deliberately low so that
    genuinely short but citable content ("Red alert: 45°C and above") passes.
    """
    body = chunk.text if chunk.heading is None else chunk.text[len(chunk.heading):]
    if not any(c.isalpha() for c in body):
        return False
    return count_tokens(body) >= 3


def coalesce_runts(chunks: list[Chunk], *, min_tokens: int, max_tokens: int) -> list[Chunk]:
    """Merge adjacent under-sized chunks on the same page.

    Sparse scanned pages — a figure with a caption, a table split across three
    blocks — otherwise yield a scatter of 40-token fragments. Each is too small
    to carry enough context to win a retrieval, and together they crowd the
    index. Merging is bounded by ``max_tokens`` so coalescing can never produce
    a chunk larger than a deliberately split one, and never crosses a page
    boundary, which would break the one-chunk-one-page citation contract.
    """
    if not chunks:
        return []
    merged: list[Chunk] = [chunks[0]]
    for nxt in chunks[1:]:
        prev = merged[-1]
        both_fit = prev.token_count + nxt.token_count <= max_tokens
        either_runt = prev.token_count < min_tokens or nxt.token_count < min_tokens
        if prev.page_number == nxt.page_number and either_runt and both_fit:
            merged[-1] = _merge_chunks(prev, nxt)
        else:
            merged.append(nxt)
    return merged


def _overlap_lines(lines: list[Any], overlap_tokens: int, use_corrected: bool = True) -> list[Any]:
    """Take whole trailing lines totalling at most ``overlap_tokens``."""
    tail: list[Any] = []
    total = 0
    for line in reversed(lines):
        n = count_tokens(line_text(line, use_corrected))
        if total + n > overlap_tokens and tail:
            break
        tail.insert(0, line)
        total += n
    return tail


def _merge_chunks(first: Chunk, second: Chunk) -> Chunk:
    """Concatenate two adjacent chunks from the same page."""
    text = f"{first.text}\n{second.text}"
    return Chunk(
        chunk_id=first.chunk_id,
        doc_id=first.doc_id,
        page_number=first.page_number,
        text=text,
        raw_text=f"{first.raw_text}\n{second.raw_text}",
        bbox=BBox.union([first.bbox, second.bbox]),
        route=first.route,
        mean_conf=float(np.mean([first.mean_conf, second.mean_conf])),
        min_conf=min(first.min_conf, second.min_conf),
        heading=first.heading or second.heading,
        block_ids=sorted(set(first.block_ids) | set(second.block_ids)),
        token_count=count_tokens(text),
    )


def chunk_document(doc: DocRecord, cfg: Config) -> list[Chunk]:
    """Chunk every page of a document, numbering chunk ids continuously."""
    chunks: list[Chunk] = []
    for page in doc.pages:
        chunks.extend(chunk_page(doc.doc_id, page, cfg, start_ordinal=len(chunks)))
    log.info(
        "document chunked",
        extra={"doc_id": doc.doc_id, "pages": doc.page_count, "chunks": len(chunks),
               "mean_tokens": round(float(np.mean([c.token_count for c in chunks])), 1) if chunks else 0.0},
    )
    return chunks


def chunk_corpus(docs: Iterable[DocRecord], cfg: Config) -> Iterator[Chunk]:
    """Chunk many documents lazily."""
    for doc in docs:
        yield from chunk_document(doc, cfg)
