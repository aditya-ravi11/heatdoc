"""Persistence for processed documents.

One JSON file per document under ``data/processed/``. Each file records the
hash of the source PDF and the hash of the ingest-relevant config subtree, so
:func:`is_up_to_date` can skip work that would produce an identical result.
That check is what makes a full-corpus re-ingest cheap enough to run repeatedly
during the ablation sweep.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from core.config import Config
from core.logging_utils import get_logger
from core.schemas import DocRecord

log = get_logger(__name__)

CURRENT_SCHEMA_VERSION = 1


def processed_path(cfg: Config, doc_id: str) -> Path:
    """Location of the processed JSON for ``doc_id``."""
    return cfg.path("paths.processed") / f"{doc_id}.json"


def save_doc(record: DocRecord, cfg: Config) -> Path:
    """Write a processed document to disk atomically.

    The write goes to a temporary file and is then renamed, so an interrupted
    run can never leave a half-written JSON that a later run would happily load.
    """
    path = processed_path(cfg, record.doc_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".json.tmp")
    temp_path.write_text(json.dumps(record.to_dict(), ensure_ascii=False))
    temp_path.replace(path)
    log.info("saved processed document", extra={"doc_id": record.doc_id, "path": str(path)})
    return path


def load_doc(cfg: Config, doc_id: str) -> DocRecord | None:
    """Load a processed document, or ``None`` if it is absent or unreadable."""
    path = processed_path(cfg, doc_id)
    if not path.exists():
        return None
    try:
        return DocRecord.from_dict(json.loads(path.read_text()))
    except (json.JSONDecodeError, KeyError) as exc:
        log.warning(
            "processed file is unreadable and will be re-ingested",
            extra={"doc_id": doc_id, "path": str(path), "error": str(exc)},
        )
        return None


def is_up_to_date(cfg: Config, doc_id: str, content_hash: str, config_hash: str) -> bool:
    """True when the stored result already reflects this PDF and this config."""
    existing = load_doc(cfg, doc_id)
    if existing is None:
        return False
    return (
        existing.schema_version == CURRENT_SCHEMA_VERSION
        and existing.content_hash == content_hash
        and existing.config_hash == config_hash
    )


def list_doc_ids(cfg: Config) -> list[str]:
    """All processed document ids, sorted."""
    directory = cfg.path("paths.processed")
    if not directory.exists():
        return []
    return sorted(p.stem for p in directory.glob("*.json"))


def iter_docs(cfg: Config) -> Iterator[DocRecord]:
    """Yield every processed document, skipping any that fail to load."""
    for doc_id in list_doc_ids(cfg):
        record = load_doc(cfg, doc_id)
        if record is not None:
            yield record
