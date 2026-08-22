#!/usr/bin/env python
"""Run the ingestion pipeline over every PDF in ``data/raw/``.

Resumable: a document whose source bytes and ingest-relevant config are both
unchanged is skipped, so re-running after adding a few PDFs costs only the new
work. Pass ``--force`` to re-ingest regardless.

Examples:
    python scripts/ingest_all.py
    python scripts/ingest_all.py --overlay configs/ablations/no_preprocess.yaml
    python scripts/ingest_all.py --docs imd_bulletin_2024 --force
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import Config, set_global_seeds
from core.ingest import content_hash, ingest_document
from core.logging_utils import get_logger, setup_logging, summarize_timings
from core.ocr import assert_tesseract_available
from core.store import is_up_to_date, save_doc

log = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="Base config file (default: configs/default.yaml)")
    parser.add_argument("--overlay", action="append", default=[], help="Ablation overlay config; repeatable")
    parser.add_argument("--docs", nargs="*", default=None, help="Only ingest these document ids")
    parser.add_argument("--force", action="store_true", help="Re-ingest even when the cached result is current")
    parser.add_argument("--limit", type=int, default=None, help="Stop after this many documents")
    parser.add_argument("--human-logs", action="store_true", help="Readable logs instead of JSON")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = Config.load(args.config, overlays=args.overlay)
    setup_logging(
        level=str(cfg.get("logging.level", "INFO")),
        as_json=bool(cfg.get("logging.json", True)) and not args.human_logs,
        log_file=cfg.path("logging.file"),
    )
    set_global_seeds(int(cfg.get("seed", 42)))

    version = assert_tesseract_available()
    log.info("tesseract ready", extra={"version": version})

    raw_dir = cfg.path("paths.raw")
    pdfs = sorted(raw_dir.glob("*.pdf"))
    if args.docs:
        wanted = set(args.docs)
        pdfs = [p for p in pdfs if p.stem in wanted]
    if args.limit is not None:
        pdfs = pdfs[: args.limit]

    if not pdfs:
        log.error(
            "no PDFs to ingest",
            extra={"raw_dir": str(raw_dir), "hint": "run scripts/fetch_corpus.py or drop PDFs into data/raw/"},
        )
        return 1

    ingest_config_hash = cfg.subtree_hash("ingest", "preprocess", "ocr")
    ingested, skipped, failed = 0, 0, 0

    for pdf_path in pdfs:
        doc_id = pdf_path.stem
        try:
            if not args.force and is_up_to_date(cfg, doc_id, content_hash(pdf_path), ingest_config_hash):
                log.info("up to date, skipping", extra={"doc_id": doc_id})
                skipped += 1
                continue
            record = ingest_document(pdf_path, cfg)
            save_doc(record, cfg)
            ingested += 1
        except Exception as exc:  # keep going; one bad PDF must not stop the corpus
            failed += 1
            log.error(
                "ingestion failed",
                extra={"doc_id": doc_id, "error": str(exc), "traceback": traceback.format_exc(limit=3)},
            )

    log.info(
        "ingest complete",
        extra={"ingested": ingested, "skipped": skipped, "failed": failed, "timings": summarize_timings()},
    )
    return 1 if failed and not ingested else 0


if __name__ == "__main__":
    raise SystemExit(main())
