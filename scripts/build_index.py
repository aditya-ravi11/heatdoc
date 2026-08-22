#!/usr/bin/env python
"""Chunk every processed document and build the FAISS + BM25 + SQLite index.

Run after ``scripts/ingest_all.py``. The chunk order this script produces
defines ``row_id`` across all three index artifacts, so the index is always
rebuilt from scratch rather than updated in place -- an incremental update that
shifted row ids would silently misalign every citation in the system.

Example:
    python scripts/build_index.py
    python scripts/build_index.py --overlay configs/ablations/retrieval_bm25_only.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from core.chunk import chunk_document
from core.config import Config, set_global_seeds
from core.index import build_index
from core.logging_utils import get_logger, setup_logging, summarize_timings
from core.store import iter_docs, list_doc_ids

log = get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="Base config file (default: configs/default.yaml)")
    parser.add_argument("--overlay", action="append", default=[], help="Ablation overlay config; repeatable")
    parser.add_argument("--human-logs", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Chunk and report, but write no index")
    args = parser.parse_args(argv)

    cfg = Config.load(args.config, overlays=args.overlay)
    setup_logging(level=cfg.get("logging.level", "INFO"), as_json=not args.human_logs,
                  log_file=cfg.get("logging.file", None))
    set_global_seeds(int(cfg.get("seed", 42)))

    doc_ids = list_doc_ids(cfg)
    if not doc_ids:
        log.error("no processed documents found; run scripts/ingest_all.py first",
                  extra={"processed_dir": str(cfg.path("paths.processed"))})
        return 1

    chunks = []
    for doc in iter_docs(cfg):
        chunks.extend(chunk_document(doc, cfg))

    if not chunks:
        log.error("chunking produced nothing", extra={"documents": len(doc_ids)})
        return 1

    tokens = np.array([c.token_count for c in chunks])
    ocr_chunks = sum(1 for c in chunks if c.route.value == "ocr")
    log.info(
        "corpus chunked",
        extra={
            "documents": len(doc_ids), "chunks": len(chunks),
            "tokens_p50": int(np.median(tokens)), "tokens_mean": round(float(tokens.mean()), 1),
            "tokens_max": int(tokens.max()),
            "ocr_chunks": ocr_chunks, "text_layer_chunks": len(chunks) - ocr_chunks,
            "mean_conf": round(float(np.mean([c.mean_conf for c in chunks])), 2),
        },
    )

    if args.dry_run:
        print(f"{len(chunks)} chunks from {len(doc_ids)} documents (dry run, nothing written)")
        return 0

    manifest = build_index(chunks, cfg)
    log.info("timings", extra={"stages": summarize_timings()})
    print(f"indexed {manifest['chunk_count']} chunks "
          f"({manifest['embedding_dim']}-d, {manifest['embedding_model']}) "
          f"into {cfg.path('paths.index')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
