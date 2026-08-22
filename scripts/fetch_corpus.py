#!/usr/bin/env python
"""Download the public document corpus into ``data/raw/``.

Source URLs live in ``configs/corpus_sources.yaml`` rather than in this file,
so the corpus can be extended without touching code. Every successful download
is recorded in ``data/raw/sources.json`` with its URL, issuing body, year, and
retrieval timestamp; ``scripts/build_manifest.py`` merges that provenance into
the manifest.

Downloads are verified: a response that is not actually a PDF is discarded
rather than saved, because several government portals answer a dead document
link with an HTML error page and HTTP 200.

Examples:
    python scripts/fetch_corpus.py --dry-run
    python scripts/fetch_corpus.py
    python scripts/fetch_corpus.py --only imd
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests
import yaml

from core.config import REPO_ROOT, Config
from core.logging_utils import get_logger, setup_logging

log = get_logger(__name__)

SOURCES_FILE = REPO_ROOT / "configs" / "corpus_sources.yaml"
PDF_MAGIC = b"%PDF"
REQUEST_TIMEOUT_S = 60
# Several state portals reject the default python-requests agent outright.
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 HeatDoc/0.1 (academic research)"

REQUIRED_FIELDS = ("doc_id", "url", "title", "issuing_body", "year", "category")


def load_sources(path: Path = SOURCES_FILE) -> list[dict[str, Any]]:
    """Read and validate the source list.

    Raises:
        FileNotFoundError: if the source list is missing.
        ValueError: if an entry is missing a required field or a doc_id repeats.
    """
    if not path.exists():
        raise FileNotFoundError(f"corpus source list not found: {path}")
    payload = yaml.safe_load(path.read_text()) or {}
    entries = payload.get("documents", [])

    seen: set[str] = set()
    for entry in entries:
        missing = [f for f in REQUIRED_FIELDS if not entry.get(f)]
        if missing:
            raise ValueError(f"source entry {entry.get('doc_id', '<no id>')!r} is missing {missing}")
        if entry["doc_id"] in seen:
            raise ValueError(f"duplicate doc_id in source list: {entry['doc_id']!r}")
        seen.add(entry["doc_id"])
    return entries


def looks_like_pdf(content: bytes, content_type: str) -> bool:
    """True when the payload really is a PDF, not an HTML error page."""
    if content[:4] == PDF_MAGIC:
        return True
    return "pdf" in content_type.lower() and len(content) > 1024 and PDF_MAGIC in content[:2048]


def sha256_of(content: bytes) -> str:
    """Content checksum, used to detect the same PDF served from two portals."""
    return hashlib.sha256(content).hexdigest()


def download_one(
    entry: dict[str, Any],
    raw_dir: Path,
    session: requests.Session,
    overwrite: bool,
    seen_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Fetch a single document.

    Args:
        seen_hashes: Maps content checksum to the ``doc_id`` that claimed it.
            Government documents are routinely mirrored across portals (NDMA
            guidelines also appear on the NIDM site), and indexing the same
            bytes under two ids makes retrieval ground truth ambiguous. When a
            checksum repeats, the later entry is recorded as ``duplicate`` and
            no file is written. Updated in place.

    Returns:
        A provenance record with a ``status`` of ``downloaded``, ``cached``,
        ``duplicate``, ``not_pdf``, or ``error``. Failures are recorded, never
        raised, so one dead government link does not abort the whole corpus
        fetch.
    """
    doc_id = entry["doc_id"]
    destination = raw_dir / f"{doc_id}.pdf"
    base = {
        "doc_id": doc_id, "title": entry["title"], "issuing_body": entry["issuing_body"],
        "year": entry["year"], "category": entry["category"], "url": entry["url"],
    }

    if destination.exists() and not overwrite:
        digest = sha256_of(destination.read_bytes())
        if seen_hashes is not None:
            seen_hashes.setdefault(digest, doc_id)
        return {**base, "status": "cached", "bytes": destination.stat().st_size, "sha256": digest,
                "retrieved_at": datetime.fromtimestamp(destination.stat().st_mtime, timezone.utc).isoformat()}

    try:
        response = session.get(entry["url"], timeout=REQUEST_TIMEOUT_S, allow_redirects=True)
        response.raise_for_status()
    except requests.RequestException as exc:
        log.warning("download failed", extra={"doc_id": doc_id, "url": entry["url"], "error": str(exc)})
        return {**base, "status": "error", "error": str(exc)}

    content = response.content
    if not looks_like_pdf(content, response.headers.get("Content-Type", "")):
        log.warning(
            "response was not a PDF; discarding",
            extra={"doc_id": doc_id, "url": entry["url"],
                   "content_type": response.headers.get("Content-Type", ""), "bytes": len(content)},
        )
        return {**base, "status": "not_pdf", "bytes": len(content)}

    digest = sha256_of(content)
    if seen_hashes is not None and digest in seen_hashes:
        original = seen_hashes[digest]
        log.warning(
            "identical PDF already fetched under another doc_id; skipping",
            extra={"doc_id": doc_id, "duplicate_of": original, "url": entry["url"], "sha256": digest},
        )
        return {**base, "status": "duplicate", "duplicate_of": original, "sha256": digest,
                "bytes": len(content)}

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(content)
    if seen_hashes is not None:
        seen_hashes[digest] = doc_id
    log.info("downloaded", extra={"doc_id": doc_id, "bytes": len(content), "path": str(destination)})
    return {**base, "status": "downloaded", "bytes": len(content), "sha256": digest,
            "retrieved_at": datetime.now(timezone.utc).isoformat()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--only", default=None, help="Only fetch entries whose category or doc_id contains this")
    parser.add_argument("--overwrite", action="store_true", help="Re-download documents already on disk")
    parser.add_argument("--dry-run", action="store_true", help="List what would be fetched, download nothing")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds to pause between requests")
    parser.add_argument("--human-logs", action="store_true")
    args = parser.parse_args(argv)

    cfg = Config.load(args.config)
    setup_logging(level="INFO", as_json=not args.human_logs)

    entries = load_sources()
    if args.only:
        needle = args.only.lower()
        entries = [e for e in entries if needle in e["category"].lower() or needle in e["doc_id"].lower()]

    if args.dry_run:
        for entry in entries:
            print(f"{entry['doc_id']:<40} {entry['category']:<22} {entry['url']}")
        print(f"\n{len(entries)} document(s) in the source list.")
        return 0

    raw_dir = cfg.path("paths.raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    records: dict[str, dict[str, Any]] = {}
    sources_path = raw_dir / "sources.json"
    if sources_path.exists():
        records = json.loads(sources_path.read_text())

    # Seed from what is already on disk so a re-run cannot re-introduce a mirror.
    seen_hashes: dict[str, str] = {}
    for existing in sorted(raw_dir.glob("*.pdf")):
        seen_hashes.setdefault(sha256_of(existing.read_bytes()), existing.stem)

    for i, entry in enumerate(entries):
        records[entry["doc_id"]] = download_one(entry, raw_dir, session, args.overwrite, seen_hashes)
        if args.delay and i < len(entries) - 1:
            time.sleep(args.delay)

    sources_path.write_text(json.dumps(records, indent=2, sort_keys=True))

    tally: dict[str, int] = {}
    for record in records.values():
        tally[record["status"]] = tally.get(record["status"], 0) + 1
    log.info("fetch complete", extra={"sources_json": str(sources_path), **tally})

    for record in sorted(records.values(), key=lambda r: r["doc_id"]):
        if record["status"] == "duplicate":
            log.warning("duplicate", extra={"doc_id": record["doc_id"],
                                            "duplicate_of": record["duplicate_of"], "url": record["url"]})
        if record["status"] in ("error", "not_pdf"):
            log.warning("unavailable", extra={"doc_id": record["doc_id"], "status": record["status"],
                                              "url": record["url"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
