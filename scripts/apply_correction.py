#!/usr/bin/env python
"""Stage 4 as a standalone pass over already-processed documents.

``ingest_all.py --force`` would also populate ``corrected_text``, but it re-OCRs
all 875 pages to do it -- roughly 45 minutes of Tesseract whose output would be
byte-identical, incurred only because changing a ``correct.*`` setting changes
the config hash the ingest cache is keyed on. This reads the processed JSON,
runs the corrector, and writes it back.

Only OCR lines below ``correct.apply_below_conf`` are sent to the model. Raw
text is never overwritten: ``Line.text`` keeps the OCR output and
``Line.corrected_text`` holds the correction, which is what lets Ablation 2
index either one and lets CER be reported before and after on the same lines.

Qualitatively, on this corpus the model fixes the common confusions
(``Tamparature`` and ``Tempernture`` both become ``Temperature``, ``Whan``
becomes ``When``) and leaves clean lines alone, but it will invent plausible
text when the input is severely garbled -- ``vinituuly < 50 otras`` became
``vinitually < 50 kmphs``. That is the failure the confidence gate and the
verification stage exist to contain, and it is why ``--report`` writes a sample
of before/after pairs rather than only aggregate counts.

Example:
    python scripts/apply_correction.py
    python scripts/apply_correction.py --docs delhi_heat_action_plan_2024_25 --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import core  # noqa: F401  -- pins OpenMP before torch loads

from core.config import Config, git_commit, set_global_seeds
from core.correct import CorrectorUnavailable, OCRCorrector, should_correct, weights_available
from core.logging_utils import get_logger, setup_logging
from core.schemas import Route
from core.store import iter_docs, list_doc_ids, load_doc, save_doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--overlay", action="append", default=[])
    parser.add_argument("--docs", nargs="*", default=None, help="Limit to these document ids")
    parser.add_argument("--dry-run", action="store_true", help="Report what would be corrected, write nothing")
    parser.add_argument("--report", default="results/correction_report.json")
    parser.add_argument("--samples", type=int, default=40, help="Before/after pairs to record")
    parser.add_argument("--human-logs", action="store_true")
    args = parser.parse_args(argv)

    cfg = Config.load(args.config, overlays=args.overlay)
    setup_logging(level="WARNING", as_json=not args.human_logs, log_file=cfg.get("logging.file", None))
    set_global_seeds(int(cfg.get("seed", 42)))

    if not weights_available(cfg):
        print("error: no trained corrector at models/ocr_corrector.\n"
              "Train one with train/train_local.py or the Colab notebook first.",
              file=sys.stderr)
        return 1

    doc_ids = args.docs or list_doc_ids(cfg)
    corrector = None if args.dry_run else OCRCorrector(cfg)

    totals = {"documents": 0, "ocr_lines": 0, "sent": 0, "changed": 0,
              "skipped_high_conf": 0, "skipped_too_long": 0, "skipped_by_gate": 0}
    samples: list[dict[str, Any]] = []
    started = time.perf_counter()
    max_chars = int(cfg.get("correct.max_input_chars", 128))

    for i, doc_id in enumerate(doc_ids, start=1):
        doc = load_doc(cfg, doc_id)
        if doc is None:
            continue
        targets = []
        for page in doc.pages:
            if page.routing.route is not Route.OCR:
                continue
            for block in page.blocks:
                for line in block.lines:
                    if not line.text.strip():
                        continue
                    # Clear first, then re-populate. Without this the pass is not
                    # idempotent with respect to the gate: tightening
                    # ``correct.min_chars`` would stop *sending* a line to the
                    # model while leaving the previous run's correction sitting
                    # on disk, so the index would keep text the current config
                    # says should never have been produced.
                    if not args.dry_run:
                        line.corrected_text = None
                    totals["ocr_lines"] += 1
                    if line.mean_conf >= float(cfg.get("correct.apply_below_conf", 90.0)):
                        totals["skipped_high_conf"] += 1
                        continue
                    if not should_correct(line.mean_conf, cfg, line.text):
                        totals["skipped_by_gate"] += 1
                        continue
                    if len(line.text) > max_chars:
                        # Outside the width the model was trained at; passing it
                        # through untouched is safer than extrapolating.
                        totals["skipped_too_long"] += 1
                        continue
                    targets.append(line)

        print(f"  [{i}/{len(doc_ids)}] {doc_id}: {len(targets)} lines to correct", flush=True)
        totals["documents"] += 1
        if args.dry_run:
            totals["sent"] += len(targets)
            continue
        if not targets:
            # Still write: the clearing pass above may have removed corrections
            # this document held under a looser gate.
            save_doc(doc, cfg)
            continue
        totals["sent"] += len(targets)

        corrected = corrector.correct_batch([ln.text for ln in targets])
        for line, new_text in zip(targets, corrected):
            line.corrected_text = new_text
            if new_text.strip() != line.text.strip():
                totals["changed"] += 1
                if len(samples) < args.samples:
                    samples.append({"doc_id": doc_id, "mean_conf": round(line.mean_conf, 1),
                                    "raw": line.text, "corrected": new_text})
        save_doc(doc, cfg)

    elapsed = time.perf_counter() - started
    report = {
        **totals,
        "change_rate": round(totals["changed"] / totals["sent"], 4) if totals["sent"] else 0.0,
        "elapsed_s": round(elapsed, 1),
        "lines_per_s": round(totals["sent"] / elapsed, 2) if elapsed else None,
        "apply_below_conf": cfg.get("correct.apply_below_conf"),
        "max_input_chars": max_chars,
        "max_new_tokens": cfg.get("correct.max_new_tokens"),
        "model_dir": str(cfg.get("correct.model_dir")),
        "git_commit": git_commit(short=True),
        "dry_run": args.dry_run,
        "samples": samples,
        "caveat": ("The corrector repairs common character confusions but invents text on "
                   "severely garbled input. Aggregate change_rate says nothing about whether "
                   "a change was an improvement; only CER against eval/ocr_gold/ does."),
    }
    out = Path(args.report)
    if not out.is_absolute():
        from core.config import REPO_ROOT
        out = REPO_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    print(f"\n  OCR lines seen        {totals['ocr_lines']:,}")
    print(f"  sent to the model     {totals['sent']:,}")
    print(f"  skipped, high conf    {totals['skipped_high_conf']:,}")
    print(f"  skipped by gate       {totals['skipped_by_gate']:,} (too short or below the confidence floor)")
    print(f"  skipped, over {max_chars} ch  {totals['skipped_too_long']:,}")
    if not args.dry_run:
        print(f"  changed               {totals['changed']:,} ({report['change_rate']:.1%} of sent)")
        print(f"  throughput            {report['lines_per_s']} lines/s over {elapsed/60:.0f} min")
    print(f"\n  report: {out}")
    if not args.dry_run:
        print("\nNext: python scripts/build_index.py && python -m eval.run_all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
