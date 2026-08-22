#!/usr/bin/env python
"""Build ``data/manifest.csv`` from processed documents and download metadata.

Columns: doc_id, title, issuing_body, year, page_count, ocr_page_count,
is_scanned, mean_ocr_conf, source_url, retrieved_at, source_path.

The scanned flag is *measured*, not asserted: it comes from how many pages the
router actually sent to OCR. Provenance fields come from
``data/raw/sources.json``, written by ``scripts/fetch_corpus.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from core.config import Config
from core.logging_utils import get_logger, setup_logging
from core.store import iter_docs

log = get_logger(__name__)

MANIFEST_COLUMNS = [
    "doc_id", "title", "issuing_body", "year", "page_count", "ocr_page_count",
    "is_scanned", "mean_ocr_conf", "source_url", "retrieved_at", "source_path",
]

UNKNOWN = "unknown"


def load_sources(cfg: Config) -> dict[str, dict[str, Any]]:
    """Load per-document provenance recorded at download time, if present."""
    path = cfg.path("paths.raw") / "sources.json"
    if not path.exists():
        log.warning(
            "no sources.json; provenance columns will be blank",
            extra={"expected_at": str(path)},
        )
        return {}
    return json.loads(path.read_text())


def build_manifest(cfg: Config) -> list[dict[str, Any]]:
    """Assemble one manifest row per processed document."""
    sources = load_sources(cfg)
    rows: list[dict[str, Any]] = []

    for record in iter_docs(cfg):
        meta = sources.get(record.doc_id, {})
        ocr_confs = [
            w.conf for page in record.pages
            for w in page.words
            if page.routing.route.value == "ocr"
        ]
        rows.append(
            {
                "doc_id": record.doc_id,
                "title": meta.get("title") or record.title,
                "issuing_body": meta.get("issuing_body", UNKNOWN),
                "year": meta.get("year", UNKNOWN),
                "page_count": record.page_count,
                "ocr_page_count": record.ocr_page_count,
                "is_scanned": record.is_scanned,
                "mean_ocr_conf": round(float(np.mean(ocr_confs)), 2) if ocr_confs else "",
                "source_url": meta.get("url", ""),
                "retrieved_at": meta.get("retrieved_at", ""),
                "source_path": record.source_path,
            }
        )
    return sorted(rows, key=lambda r: str(r["doc_id"]))


def write_manifest(rows: list[dict[str, Any]], path: Path) -> None:
    """Write the manifest CSV, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--human-logs", action="store_true")
    args = parser.parse_args(argv)

    cfg = Config.load(args.config)
    setup_logging(level="INFO", as_json=not args.human_logs)

    rows = build_manifest(cfg)
    if not rows:
        log.error("no processed documents found; run scripts/ingest_all.py first")
        return 1

    path = cfg.path("paths.manifest")
    write_manifest(rows, path)

    scanned = sum(1 for r in rows if r["is_scanned"])
    log.info(
        "manifest written",
        extra={
            "path": str(path), "documents": len(rows), "scanned": scanned,
            "born_digital": len(rows) - scanned,
            "total_pages": sum(int(r["page_count"]) for r in rows),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
