#!/usr/bin/env python
"""Build the OCR-correction training set and export it for Colab.

Clean text comes from pages that took the text-layer route, so the targets are
genuinely clean rather than OCR output the model would learn to reproduce. Each
clean line is corrupted by :mod:`train.noise_generator` at a rate drawn from the
confidence distribution measured over this corpus's real OCR pages.

The split is by **document**, not by line. Splitting by line would put a
sentence from a document's page 4 in train and its near-duplicate on page 5 in
validation, and the IMD bulletins are highly repetitive -- the validation score
would then measure memorisation. Document-level splitting keeps the two sides
genuinely disjoint.

Writes to ``train/data/``:
    train.jsonl, val.jsonl   {"noisy", "clean", "conf", "doc_id"} per line
    confidences.json         the empirical distribution, for reproducing noise
    dataset_card.json        counts, config hash, git commit, realised CER

Example:
    python scripts/export_training_data.py
    python scripts/export_training_data.py --max-pairs 40000 --val-fraction 0.1
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from core.config import Config, git_commit, set_global_seeds
from core.logging_utils import get_logger, setup_logging
from core.schemas import Route
from core.store import iter_docs
from train.noise_generator import (
    ConfidenceSampler, OCRNoiseGenerator, character_error_rate,
)

log = get_logger(__name__)

MIN_CHARS = 30
MAX_CHARS = 480


def is_usable_clean_line(text: str) -> bool:
    """Keep lines that are real prose, not page furniture or table rubble.

    Training on folio numbers and dotted leaders teaches the model to emit
    them, and they carry no correctable structure.
    """
    stripped = text.strip()
    if not (MIN_CHARS <= len(stripped) <= MAX_CHARS):
        return False
    letters = sum(c.isalpha() for c in stripped)
    if letters / len(stripped) < 0.55:
        return False
    if len(stripped.split()) < 5:
        return False
    # Dotted leaders and rules from contents pages.
    if stripped.count(".") > len(stripped) * 0.2:
        return False
    return True


def collect_clean_lines(cfg: Config) -> dict[str, list[str]]:
    """Gather clean text-layer lines, keyed by document id."""
    by_doc: dict[str, list[str]] = {}
    for doc in iter_docs(cfg):
        lines: list[str] = []
        for page in doc.pages:
            if page.routing.route is not Route.TEXT_LAYER:
                continue
            for block in page.blocks:
                for line in block.lines:
                    if is_usable_clean_line(line.text):
                        lines.append(" ".join(line.text.split()))
        if lines:
            by_doc[doc.doc_id] = lines
    return by_doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--overlay", action="append", default=[])
    parser.add_argument("--out", default="train/data", help="Output directory")
    parser.add_argument("--max-pairs", type=int, default=60000)
    parser.add_argument("--val-fraction", type=float, default=0.12,
                        help="Fraction of DOCUMENTS held out, not lines")
    parser.add_argument("--variants", type=int, default=2,
                        help="Noisy variants per clean line, each at its own sampled rate")
    parser.add_argument("--human-logs", action="store_true")
    args = parser.parse_args(argv)

    cfg = Config.load(args.config, overlays=args.overlay)
    setup_logging(level=cfg.get("logging.level", "INFO"), as_json=not args.human_logs,
                  log_file=cfg.get("logging.file", None))
    seed = int(cfg.get("seed", 42))
    set_global_seeds(seed)

    by_doc = collect_clean_lines(cfg)
    if not by_doc:
        log.error("no clean text-layer lines found; run scripts/ingest_all.py first")
        return 1

    sampler = ConfidenceSampler.from_processed(cfg.path("paths.processed"))
    log.info("confidence distribution measured",
             extra={"ocr_lines": len(sampler.confidences),
                    "p50": round(float(np.percentile(sampler.confidences, 50)), 1),
                    "p10": round(float(np.percentile(sampler.confidences, 10)), 1)})

    doc_ids = sorted(by_doc)
    rng = random.Random(seed)
    rng.shuffle(doc_ids)
    n_val = max(1, int(len(doc_ids) * args.val_fraction))
    val_docs, train_docs = set(doc_ids[:n_val]), set(doc_ids[n_val:])

    generator = OCRNoiseGenerator(seed=seed, sampler=sampler)
    rows: list[dict] = []
    for doc_id in doc_ids:
        for text in by_doc[doc_id]:
            for _ in range(args.variants):
                conf = sampler.sample(generator.rng)
                from train.noise_generator import NoiseProfile
                profile = NoiseProfile.from_confidence(conf)
                noisy = generator.corrupt(text, profile)
                rows.append({"noisy": noisy, "clean": text, "conf": round(conf, 1),
                             "doc_id": doc_id, "split": "val" if doc_id in val_docs else "train"})

    rng.shuffle(rows)
    if len(rows) > args.max_pairs:
        rows = rows[:args.max_pairs]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]

    for name, subset in (("train", train_rows), ("val", val_rows)):
        with (out_dir / f"{name}.jsonl").open("w") as fh:
            for r in subset:
                fh.write(json.dumps({k: r[k] for k in ("noisy", "clean", "conf", "doc_id")}) + "\n")

    sampler.save(out_dir / "confidences.json")

    cers = [character_error_rate(r["clean"], r["noisy"]) for r in rows[:3000]]
    card = {
        "train_pairs": len(train_rows), "val_pairs": len(val_rows),
        "train_documents": len(train_docs & set(by_doc)), "val_documents": len(val_docs),
        "val_document_ids": sorted(val_docs),
        "variants_per_line": args.variants,
        "split": "by document, not by line: the IMD bulletins repeat near-identical "
                 "sentences across pages, so a line-level split would measure memorisation",
        "clean_source": "text-layer pages only",
        "injected_cer": {
            "p10": round(float(np.percentile(cers, 10)), 4),
            "p50": round(float(np.percentile(cers, 50)), 4),
            "p90": round(float(np.percentile(cers, 90)), 4),
            "mean": round(float(np.mean(cers)), 4),
            "share_near_clean_below_2pct": round(float(np.mean(np.array(cers) < 0.02)), 3),
            "share_damaged_above_15pct": round(float(np.mean(np.array(cers) > 0.15)), 3),
        },
        "confidence_source_lines": len(sampler.confidences),
        "seed": seed,
        "git_commit": git_commit(),
        "config_hash": cfg.config_hash,
        "warning": "Synthetic noise. A model trained here and scored against the same "
                   "generator measures self-consistency, not real OCR error. Headline "
                   "CER/WER must come from eval/ocr_gold/ (hand-transcribed pages).",
    }
    (out_dir / "dataset_card.json").write_text(json.dumps(card, indent=2))

    log.info("training data exported", extra={"out": str(out_dir), **{
        k: card[k] for k in ("train_pairs", "val_pairs", "train_documents", "val_documents")}})
    print(f"\nwrote {len(train_rows)} train / {len(val_rows)} val pairs to {out_dir}")
    print(f"held-out documents ({len(val_docs)}): {', '.join(sorted(val_docs))}")
    print(f"injected CER: p50={card['injected_cer']['p50']:.3f}  "
          f"mean={card['injected_cer']['mean']:.3f}  "
          f"near-clean={card['injected_cer']['share_near_clean_below_2pct']:.0%}  "
          f"damaged={card['injected_cer']['share_damaged_above_15pct']:.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
