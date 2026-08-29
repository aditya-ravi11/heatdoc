#!/usr/bin/env python
"""Ablation 1: image preprocessing, measured on OCR output quality.

Preprocessing changes what Tesseract reads, not what the retriever ranks, so it
cannot be evaluated the way Ablations 3-6 are. It also cannot be folded into
``eval.run_all``: each arm requires re-OCRing pages, and a full-corpus re-ingest
per arm is roughly 30-60 minutes. This script therefore re-OCRs a **sample** of
real scanned pages under each preprocessing configuration and reports what
changed.

What is measured, in order of how much it is worth:

**CER and WER** against ``eval/ocr_gold/``, when those hand transcriptions
exist. This is the only direct measure of whether preprocessing helped, and the
only one reported as a headline number.

**Mean word confidence and word yield**, always. These are proxies and are
labelled as such. Tesseract's confidence is self-reported and a configuration
can raise it while dropping text -- thresholding that erases faint characters
produces fewer, more confident words. Reporting yield alongside confidence is
what makes that visible rather than hidden, and it is why neither is presented
as a quality score on its own.

Example:
    python scripts/ablate_preprocessing.py --pages 24
    python scripts/ablate_preprocessing.py --pages 40 --human-logs
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import core  # noqa: F401  -- pins OpenMP before torch/faiss load

try:
    import pymupdf
except ImportError:  # pragma: no cover - name differs by version
    import fitz as pymupdf

from core.config import Config, git_commit, set_global_seeds
from core.ingest import ingest_page
from core.logging_utils import get_logger, setup_logging
from core.schemas import Route
from core.store import iter_docs
from eval import metrics as M

log = get_logger(__name__)

A = "configs/ablations"

ARMS: list[tuple[str, list[str], str]] = [
    ("full_preprocessing", [], "all steps enabled (baseline)"),
    ("no_preprocess", [f"{A}/no_preprocess.yaml"], "raw raster straight to Tesseract"),
    ("no_deskew", [f"{A}/no_deskew.yaml"], "everything except page straightening"),
    ("deskew_only", [f"{A}/deskew_only.yaml"], "straightening alone"),
    ("no_denoise", [f"{A}/no_denoise.yaml"], "everything except denoising"),
    ("no_threshold", [f"{A}/no_threshold.yaml"], "everything except binarisation"),
    ("deskew_hough", [f"{A}/deskew_hough.yaml"], "Hough skew estimator"),
    ("deskew_min_area_rect", [f"{A}/deskew_min_area_rect.yaml"], "minAreaRect skew estimator"),
]


def sample_pages(cfg: Config, limit: int, seed: int) -> list[tuple[str, int]]:
    """Pick OCR pages to re-process, spread across documents.

    Prefers pages that already carry hand transcriptions, so the run reports a
    real CER wherever ground truth exists, then fills the rest with substantial
    OCR pages from as many documents as possible.
    """
    gold = M.load_ocr_gold(cfg.path("eval.ocr_gold_dir")
                           if "eval.ocr_gold_dir" in cfg else Path("eval/ocr_gold"))
    chosen: list[tuple[str, int]] = [k for k in sorted(gold)][:limit]

    if len(chosen) < limit:
        candidates: list[tuple[str, int, int]] = []
        for doc in iter_docs(cfg):
            for page in doc.pages:
                if page.routing.route is not Route.OCR:
                    continue
                words = len(page.words)
                if words >= 80 and (doc.doc_id, page.page_number) not in set(chosen):
                    candidates.append((doc.doc_id, page.page_number, words))
        # Round-robin over documents so one long booklet cannot dominate.
        by_doc: dict[str, list[tuple[str, int, int]]] = {}
        for doc_id, page_number, words in sorted(candidates, key=lambda c: -c[2]):
            by_doc.setdefault(doc_id, []).append((doc_id, page_number, words))
        rng = np.random.default_rng(seed)
        order = sorted(by_doc)
        rng.shuffle(order)
        index = 0
        while len(chosen) < limit and any(by_doc.values()):
            doc_id = order[index % len(order)]
            index += 1
            if by_doc.get(doc_id):
                d, p, _ = by_doc[doc_id].pop(0)
                chosen.append((d, p))
    return chosen[:limit]


def run_arm(name: str, overlays: list[str], note: str, pages: list[tuple[str, int]],
            base_config: str | None, gold: dict[tuple[str, int], str]) -> dict[str, Any]:
    """Re-OCR every sampled page under one preprocessing configuration."""
    cfg = Config.load(base_config, overlays=overlays)
    raw_dir = cfg.path("paths.raw")

    confidences: list[float] = []
    word_counts: list[int] = []
    cers: list[float] = []
    wers: list[float] = []
    durations: list[float] = []
    failures = 0

    for doc_id, page_number in pages:
        pdf_path = raw_dir / f"{doc_id}.pdf"
        if not pdf_path.exists():
            failures += 1
            continue
        try:
            started = time.perf_counter()
            with pymupdf.open(pdf_path) as pdf:
                record = ingest_page(pdf[page_number - 1], page_number, cfg, doc_hash=name)
            durations.append((time.perf_counter() - started) * 1000.0)
        except Exception as exc:  # noqa: BLE001 - one bad page must not void the arm
            log.warning("page failed", extra={"doc_id": doc_id, "page": page_number,
                                              "arm": name, "error": str(exc)})
            failures += 1
            continue

        words = record.words
        word_counts.append(len(words))
        if words:
            confidences.append(float(np.mean([w.conf for w in words])))

        truth = gold.get((doc_id, page_number))
        if truth:
            text = "\n".join(ln.text for b in record.blocks for ln in b.lines)
            cers.append(M.character_error_rate(truth, text))
            wers.append(M.word_error_rate(truth, text))

    row: dict[str, Any] = {
        "arm": name, "note": note, "pages": len(word_counts), "failed_pages": failures,
        "mean_conf": round(float(np.mean(confidences)), 2) if confidences else None,
        "median_conf": round(float(np.median(confidences)), 2) if confidences else None,
        "mean_words_per_page": round(float(np.mean(word_counts)), 1) if word_counts else None,
        "total_words": int(sum(word_counts)),
        "median_ms_per_page": round(float(np.median(durations)), 1) if durations else None,
        "deskew": cfg.get("preprocess.deskew.enabled"),
        "deskew_method": cfg.get("preprocess.deskew.method"),
        "denoise": cfg.get("preprocess.denoise.enabled"),
        "threshold": cfg.get("preprocess.threshold.enabled"),
        "preprocess_enabled": cfg.get("preprocess.enabled"),
        "config_hash": cfg.config_hash,
    }
    if cers:
        row.update({"cer_mean": round(float(np.mean(cers)), 4),
                    "wer_mean": round(float(np.mean(wers)), 4),
                    "cer_pages": len(cers), "ground_truth": "hand_transcribed"})
    else:
        row.update({"cer_mean": None, "wer_mean": None, "cer_pages": 0,
                    "ground_truth": "NOT_AVAILABLE: no hand transcriptions in eval/ocr_gold/"})
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--pages", type=int, default=24,
                        help="Pages to re-OCR per arm (each arm re-OCRs the same pages)")
    parser.add_argument("--only", default=None, help="Run only arms whose name contains this")
    parser.add_argument("--human-logs", action="store_true")
    args = parser.parse_args(argv)

    cfg = Config.load(args.config)
    setup_logging(level="WARNING", as_json=not args.human_logs,
                  log_file=cfg.get("logging.file", None))
    seed = int(cfg.get("seed", 42))
    set_global_seeds(seed)

    pages = sample_pages(cfg, args.pages, seed)
    if not pages:
        print("no OCR pages available; run scripts/ingest_all.py first", file=sys.stderr)
        return 1

    gold = M.load_ocr_gold(cfg.path("eval.ocr_gold_dir")
                           if "eval.ocr_gold_dir" in cfg else Path("eval/ocr_gold"))
    arms = [a for a in ARMS if not args.only or args.only.lower() in a[0].lower()]

    print(f"\nAblation 1: preprocessing")
    print(f"{len(pages)} sampled OCR pages x {len(arms)} arms")
    print(f"hand-transcribed pages among them: {sum(1 for p in pages if p in gold)}")
    if not gold:
        print("CER/WER will read NOT_AVAILABLE; confidence and word yield are proxies only.\n")
    else:
        print()

    rows: list[dict[str, Any]] = []
    for name, overlays, note in arms:
        started = time.perf_counter()
        row = run_arm(name, overlays, note, pages, args.config, gold)
        row["wall_clock_s"] = round(time.perf_counter() - started, 1)
        row["git_commit"] = git_commit(short=True)
        row["seed"] = seed
        rows.append(row)
        cer = f"{row['cer_mean']:.4f}" if row["cer_mean"] is not None else "n/a"
        conf = f"{row['mean_conf']:.2f}" if row["mean_conf"] is not None else "FAILED"
        words = f"{row['mean_words_per_page']:.1f}" if row["mean_words_per_page"] is not None else "0"
        print(f"  {name:<22} conf={conf:>7}  words/page={words:>7}  "
              f"CER={cer:>7}  ({row['wall_clock_s']}s, {row['failed_pages']} page failures)")

    out = cfg.path("paths.results") / "preprocessing_ablation.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    baseline = next((r for r in rows if r["arm"] == "full_preprocessing"), None)
    if baseline and baseline["mean_conf"]:
        print("\nrelative to full preprocessing:")
        for r in rows:
            if r["arm"] == "full_preprocessing":
                continue
            if not r["mean_conf"]:
                print(f"  {r['arm']:<22} FAILED to produce any text ({r['failed_pages']} page failures)")
                continue
            d_conf = r["mean_conf"] - baseline["mean_conf"]
            d_words = ((r["mean_words_per_page"] or 0) - (baseline["mean_words_per_page"] or 0))
            print(f"  {r['arm']:<22} conf {d_conf:+6.2f}   words/page {d_words:+7.1f}")
        print("\nA confidence gain with a word-yield loss is not an improvement: it usually")
        print("means characters were erased rather than read. Only CER against the")
        print("hand-transcribed pages settles it.")

    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
