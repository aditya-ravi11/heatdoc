"""Stage 6: indexing.

Three artifacts are built over the same chunk list and kept in lockstep:

``chunks.faiss``
    Dense vectors from ``index.embedding_model``, L2-normalised into a
    flat inner-product index so inner product *is* cosine similarity.
``bm25.pkl``
    A lexical index over the same chunks. Government documents are full of
    exact tokens a dense model blurs together — "40.5", "Section 3.2",
    "Ahmedabad" — and BM25 is what recovers them.
``metadata.sqlite3``
    Chunk text and provenance, plus the columns the brief requires filtering
    on: year, issuing body, and OCR confidence.

The FAISS row index, the BM25 corpus position, and the SQLite ``rowid`` are all
the same integer. That is load-bearing: fusion in :mod:`core.retrieve` merges
result lists by that integer, so if the three ever drift the system will cite
confidently and wrongly. :func:`load_index` therefore re-checks the counts and
the chunk-list fingerprint on every load rather than trusting them.
"""

from __future__ import annotations

import json
import pickle
import re
import sqlite3
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from core.chunk import Chunk
from core.config import Config
from core.logging_utils import StageTimer, get_logger

log = get_logger(__name__)

FAISS_FILE = "chunks.faiss"
BM25_FILE = "bm25.pkl"
MANIFEST_FILE = "index_manifest.json"

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    row_id      INTEGER PRIMARY KEY,
    chunk_id    TEXT    NOT NULL UNIQUE,
    doc_id      TEXT    NOT NULL,
    page_number INTEGER NOT NULL,
    text        TEXT    NOT NULL,
    raw_text    TEXT    NOT NULL,
    heading     TEXT,
    route       TEXT    NOT NULL,
    mean_conf   REAL    NOT NULL,
    min_conf    REAL    NOT NULL,
    token_count INTEGER NOT NULL,
    bbox        TEXT    NOT NULL,
    block_ids   TEXT    NOT NULL,
    title        TEXT,
    issuing_body TEXT,
    year         INTEGER
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc  ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_page ON chunks(doc_id, page_number);
CREATE INDEX IF NOT EXISTS idx_chunks_conf ON chunks(mean_conf);
CREATE INDEX IF NOT EXISTS idx_chunks_year ON chunks(year);
"""


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenisation shared by BM25 build and query.

    Decimal points inside numbers are preserved so that ``40.5`` survives as one
    token; splitting it into ``40`` and ``5`` is how a threshold lookup silently
    starts matching the wrong temperature.
    """
    return _TOKEN_RE.findall(text.lower())


def fingerprint(chunks: Sequence[Chunk]) -> str:
    """Order-sensitive digest of a chunk list, used to detect index drift."""
    h = sha256()
    for c in chunks:
        h.update(c.chunk_id.encode())
        h.update(b"\x00")
        h.update(c.text.encode())
        h.update(b"\x01")
    return h.hexdigest()


@dataclass
class IndexPaths:
    """Filesystem locations of the three index artifacts."""

    root: Path

    @property
    def faiss(self) -> Path:
        """Path to the dense vector index."""
        return self.root / FAISS_FILE

    @property
    def bm25(self) -> Path:
        """Path to the pickled lexical index."""
        return self.root / BM25_FILE

    @property
    def manifest(self) -> Path:
        """Path to the index manifest."""
        return self.root / MANIFEST_FILE

    def sqlite(self, cfg: Config) -> Path:
        """Path to the chunk metadata database."""
        return self.root / str(cfg.get("index.sqlite_file", "metadata.sqlite3"))


def index_paths(cfg: Config) -> IndexPaths:
    """Locations of the three index artifacts for this config."""
    return IndexPaths(cfg.path("paths.index"))


_EMBEDDER_CACHE: dict[tuple[str, str], Any] = {}


def load_embedder(cfg: Config):
    """Load and memoise the sentence-transformers encoder named in the config.

    Memoisation is not an optimisation detail here. Without it the encoder is
    rebuilt from disk on every query, which costs roughly five seconds a call
    and dominates the latency table -- the measurement would be reporting model
    loading rather than retrieval. Keyed on (model, device) so an ablation that
    switches either one still gets the right encoder.

    Raises:
        RuntimeError: with the download hint, when the model is unavailable.
            The pipeline must never silently fall back to a different encoder —
            the index and the query encoder have to agree exactly.
    """
    from sentence_transformers import SentenceTransformer

    model_name = str(cfg.require("index.embedding_model"))
    device = str(cfg.get("index.embedding_device", "cpu"))
    key = (model_name, device)
    if key not in _EMBEDDER_CACHE:
        try:
            _EMBEDDER_CACHE[key] = SentenceTransformer(model_name, device=device)
        except Exception as exc:  # noqa: BLE001 - surfaced with remediation below
            raise RuntimeError(
                f"could not load embedding model {model_name!r} on device {device!r}: {exc}\n"
                f"If this is a first run, it needs to download once:\n"
                f"    python -c \"from sentence_transformers import SentenceTransformer; "
                f"SentenceTransformer('{model_name}')\""
            ) from exc
    return _EMBEDDER_CACHE[key]


def embed_passages(chunks: Sequence[Chunk], cfg: Config, embedder: Any | None = None) -> np.ndarray:
    """Encode chunk text into a ``(n, dim)`` float32 matrix.

    bge models are asymmetric: the query prefix belongs on queries only, never
    on passages. Applying it here too would collapse the distinction the model
    was trained to make.
    """
    embedder = embedder or load_embedder(cfg)
    vectors = embedder.encode(
        [c.text for c in chunks],
        batch_size=int(cfg.get("index.embedding_batch_size", 32)),
        normalize_embeddings=bool(cfg.get("index.normalize_embeddings", True)),
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def embed_query(query: str, cfg: Config, embedder: Any | None = None) -> np.ndarray:
    """Encode one query, applying the model's query prefix."""
    embedder = embedder or load_embedder(cfg)
    prefixed = str(cfg.get("index.query_prefix", "")) + query
    vector = embedder.encode(
        [prefixed],
        normalize_embeddings=bool(cfg.get("index.normalize_embeddings", True)),
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vector, dtype=np.float32)


def _build_faiss(vectors: np.ndarray, cfg: Config):
    import faiss

    kind = str(cfg.get("index.faiss_index_type", "flat_ip"))
    dim = int(vectors.shape[1])
    if kind == "flat_ip":
        index = faiss.IndexFlatIP(dim)
    elif kind == "flat_l2":
        index = faiss.IndexFlatL2(dim)
    else:
        raise ValueError(f"unsupported index.faiss_index_type: {kind!r}")
    index.add(vectors)
    return index


def _write_sqlite(
    chunks: Sequence[Chunk],
    path: Path,
    doc_meta: dict[str, dict[str, Any]] | None,
) -> None:
    """Write chunk rows, keying ``row_id`` to list position."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    try:
        con.executescript(SCHEMA)
        meta = doc_meta or {}
        con.executemany(
            "INSERT INTO chunks (row_id, chunk_id, doc_id, page_number, text, raw_text, heading,"
            " route, mean_conf, min_conf, token_count, bbox, block_ids, title, issuing_body, year)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    i, c.chunk_id, c.doc_id, c.page_number, c.text, c.raw_text, c.heading,
                    c.route.value, c.mean_conf, c.min_conf, c.token_count,
                    json.dumps(c.bbox.to_dict()), json.dumps(c.block_ids),
                    meta.get(c.doc_id, {}).get("title"),
                    meta.get(c.doc_id, {}).get("issuing_body"),
                    _as_int(meta.get(c.doc_id, {}).get("year")),
                )
                for i, c in enumerate(chunks)
            ],
        )
        con.commit()
    finally:
        con.close()


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def load_doc_metadata(cfg: Config) -> dict[str, dict[str, Any]]:
    """Read per-document title/issuing body/year from ``data/manifest.csv``.

    Returns an empty mapping when the manifest is absent, so indexing still
    works before the manifest is built; the filter columns are simply null.
    """
    import csv

    path = cfg.path("paths.manifest")
    if not path.exists():
        log.warning("manifest missing; index filter columns will be null", extra={"path": str(path)})
        return {}
    with path.open(newline="") as fh:
        return {row["doc_id"]: row for row in csv.DictReader(fh)}


def build_index(chunks: Sequence[Chunk], cfg: Config) -> dict[str, Any]:
    """Build and persist all three index artifacts.

    Args:
        chunks: Chunks in a fixed order. That order defines ``row_id`` and must
            be reproduced exactly to reuse the index.

    Returns:
        The manifest dict that was written alongside the artifacts.

    Raises:
        ValueError: if ``chunks`` is empty, or contains duplicate chunk ids.
    """
    if not chunks:
        raise ValueError("refusing to build an index over zero chunks")
    ids = [c.chunk_id for c in chunks]
    if len(set(ids)) != len(ids):
        dupes = {i for i in ids if ids.count(i) > 1}
        raise ValueError(f"duplicate chunk ids would corrupt row alignment: {sorted(dupes)[:5]}")

    import faiss
    from rank_bm25 import BM25Okapi

    paths = index_paths(cfg)
    paths.root.mkdir(parents=True, exist_ok=True)

    with StageTimer("index.embed", log, chunks=len(chunks)):
        vectors = embed_passages(chunks, cfg)
    with StageTimer("index.faiss", log):
        faiss.write_index(_build_faiss(vectors, cfg), str(paths.faiss))
    with StageTimer("index.bm25", log):
        bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
        paths.bm25.write_bytes(pickle.dumps(bm25))
    with StageTimer("index.sqlite", log):
        _write_sqlite(chunks, paths.sqlite(cfg), load_doc_metadata(cfg))

    manifest = {
        "chunk_count": len(chunks),
        "embedding_model": cfg.require("index.embedding_model"),
        "embedding_dim": int(vectors.shape[1]),
        "faiss_index_type": cfg.get("index.faiss_index_type", "flat_ip"),
        "fingerprint": fingerprint(chunks),
        "chunk_config_hash": cfg.subtree_hash("chunk", "index"),
        **cfg.provenance(),
    }
    paths.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    log.info("index built", extra={"chunks": len(chunks), "dim": int(vectors.shape[1]),
                                   "path": str(paths.root)})
    return manifest


@dataclass
class LoadedIndex:
    """The three artifacts plus the chunk rows they describe, verified aligned."""

    faiss_index: Any
    bm25: Any
    chunks: list[Chunk]
    manifest: dict[str, Any]
    sqlite_path: Path

    def __len__(self) -> int:
        return len(self.chunks)

    def connect(self) -> sqlite3.Connection:
        """Open a read connection to the metadata database."""
        con = sqlite3.connect(f"file:{self.sqlite_path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        return con


def chunks_from_sqlite(path: Path) -> list[Chunk]:
    """Rehydrate chunks from the metadata database, ordered by ``row_id``."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute("SELECT * FROM chunks ORDER BY row_id").fetchall()
    finally:
        con.close()
    return [
        Chunk.from_dict({
            "chunk_id": r["chunk_id"], "doc_id": r["doc_id"], "page_number": r["page_number"],
            "text": r["text"], "raw_text": r["raw_text"], "bbox": json.loads(r["bbox"]),
            "route": r["route"], "mean_conf": r["mean_conf"], "min_conf": r["min_conf"],
            "heading": r["heading"], "block_ids": json.loads(r["block_ids"]),
            "token_count": r["token_count"],
        })
        for r in rows
    ]


def load_index(cfg: Config) -> LoadedIndex:
    """Load the index, verifying that its three artifacts still agree.

    Raises:
        FileNotFoundError: if the index has not been built, naming the command
            that builds it.
        RuntimeError: if the artifacts disagree on chunk count. Silently
            tolerating that would misalign every citation.
    """
    import faiss

    paths = index_paths(cfg)
    missing = [p.name for p in (paths.faiss, paths.bm25, paths.manifest) if not p.exists()]
    sqlite_path = paths.sqlite(cfg)
    if not sqlite_path.exists():
        missing.append(sqlite_path.name)
    if missing:
        raise FileNotFoundError(
            f"index artifacts missing from {paths.root}: {', '.join(missing)}\n"
            f"Build the index first:\n    python scripts/build_index.py"
        )

    manifest = json.loads(paths.manifest.read_text())
    chunks = chunks_from_sqlite(sqlite_path)
    faiss_index = faiss.read_index(str(paths.faiss))
    bm25 = pickle.loads(paths.bm25.read_bytes())

    counts = {"sqlite": len(chunks), "faiss": int(faiss_index.ntotal),
              "manifest": int(manifest.get("chunk_count", -1))}
    if len(set(counts.values())) != 1:
        raise RuntimeError(
            f"index artifacts disagree on chunk count: {counts}. "
            f"The index is stale or partially written; rebuild with scripts/build_index.py"
        )
    if fingerprint(chunks) != manifest.get("fingerprint"):
        raise RuntimeError(
            "index fingerprint does not match the stored chunks; rebuild with scripts/build_index.py"
        )

    if manifest.get("embedding_model") != cfg.get("index.embedding_model"):
        raise RuntimeError(
            f"index was built with {manifest.get('embedding_model')!r} but config asks for "
            f"{cfg.get('index.embedding_model')!r}; query and passage vectors would not be comparable. "
            f"Rebuild the index."
        )

    log.info("index loaded", extra={"chunks": len(chunks), "dim": manifest.get("embedding_dim")})
    return LoadedIndex(faiss_index, bm25, chunks, manifest, sqlite_path)
