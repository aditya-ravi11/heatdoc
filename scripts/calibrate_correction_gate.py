#!/usr/bin/env python
"""Choose the OCR-correction gate from the corpus rather than by assertion.

``correct.apply_below_conf`` alone admits every low-confidence OCR line to the
corrector. On this corpus that is the wrong population: the bottom confidence
tier is dominated by chart axis labels, rotated captions, and pages printed in
Odia, Gujarati, and Hindi that were OCR'd with ``lang: eng``. None of those are
damaged English, so none of them are repairable -- and a byt5 corrector handed
unrepairable input does not decline, it invents. ``EAI AC TTIOIN) ANY`` became
``AND``; ``oon oe`` became ``on on one``.

This script sweeps a grid of gates over the raw/corrected pairs **already
stored** in ``data/processed/`` by ``scripts/apply_correction.py``, so it makes
no model calls and runs in seconds. Re-running it after a re-correction pass
re-reads whatever is on disk at that moment.

What it can and cannot measure, stated plainly:

Without hand transcriptions there is no ground truth here, so no column in the
output says whether a correction was *right*. What the columns do say is
whether a correction was *destructive*, which is a different and weaker claim:
a line that loses a third of its characters, or empties out entirely, has not
been repaired under any reading. ``severe_shrink`` and ``emptied`` are
therefore damage proxies and are labelled as such. CER against
``eval/ocr_gold/`` is the only measurement that settles quality, and it stays
``NOT_AVAILABLE`` until those pages are transcribed.

Writes ``results/correction_gate_calibration.csv``.

Example:
    python scripts/calibrate_correction_gate.py
    python scripts/calibrate_correction_gate.py --conf-floors 0 30 40 50
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import core  # noqa: F401  -- pins OpenMP before torch/faiss load

from core.config import Config, git_commit
from core.logging_utils import setup_logging
from core.schemas import Route
from core.store import iter_docs

# A correction that drops this share of the input's characters has not repaired
# the line under any reading; it has deleted it.
SHRINK_LIMIT = 0.30
# Growth is the hallucination direction: the model padding an unreadable
# fragment out into fluent text that was never on the page.
GROWTH_LIMIT = 0.50


def collect_pairs(cfg: Config) -> list[dict[str, Any]]:
    """Every OCR line that was sent to the corrector, with its before and after."""
    pairs: list[dict[str, Any]] = []
    for doc in iter_docs(cfg):
        for page in doc.pages:
            if page.routing.route is not Route.OCR:
                continue
            for block in page.blocks:
                for line in block.lines:
                    if line.corrected_text is None:
                        continue
                    raw = line.text.strip()
                    new = line.corrected_text.strip()
                    if not raw:
                        continue
                    pairs.append({
                        "doc_id": doc.doc_id,
                        "page": page.page_number,
                        "mean_conf": float(line.mean_conf),
                        "raw_len": len(raw),
                        "delta": (len(new) - len(raw)) / len(raw),
                        "changed": new != raw,
                        "emptied": not new,
                    })
    return pairs


def score_gate(pairs: list[dict[str, Any]], conf_floor: float, min_chars: int) -> dict[str, Any]:
    kept = [p for p in pairs
            if p["mean_conf"] >= conf_floor and p["raw_len"] >= min_chars]
    n = len(kept)
    if not n:
        return {"conf_floor": conf_floor, "min_chars": min_chars, "lines": 0,
                "share_of_current": 0.0, "changed": 0, "change_rate": None,
                "severe_shrink": 0, "severe_shrink_rate": None,
                "severe_growth": 0, "severe_growth_rate": None,
                "emptied": 0, "median_raw_len": None, "median_conf": None}
    shrink = sum(1 for p in kept if p["delta"] <= -SHRINK_LIMIT)
    growth = sum(1 for p in kept if p["delta"] >= GROWTH_LIMIT)
    changed = sum(1 for p in kept if p["changed"])
    return {
        "conf_floor": conf_floor,
        "min_chars": min_chars,
        "lines": n,
        "share_of_current": round(n / len(pairs), 4),
        "changed": changed,
        "change_rate": round(changed / n, 4),
        "severe_shrink": shrink,
        "severe_shrink_rate": round(shrink / n, 4),
        "severe_growth": growth,
        "severe_growth_rate": round(growth / n, 4),
        "emptied": sum(1 for p in kept if p["emptied"]),
        "median_raw_len": int(np.median([p["raw_len"] for p in kept])),
        "median_conf": round(float(np.median([p["mean_conf"] for p in kept])), 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--overlay", action="append", default=[])
    parser.add_argument("--conf-floors", type=float, nargs="*",
                        default=[0.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    parser.add_argument("--min-chars", type=int, nargs="*",
                        default=[0, 10, 15, 20, 25, 30])
    parser.add_argument("--human-logs", action="store_true")
    args = parser.parse_args(argv)

    cfg = Config.load(args.config, overlays=args.overlay)
    setup_logging(level="WARNING", as_json=not args.human_logs,
                  log_file=cfg.get("logging.file", None))

    pairs = collect_pairs(cfg)
    if not pairs:
        print("no corrected lines on disk; run scripts/apply_correction.py first",
              file=sys.stderr)
        return 1

    rows = [score_gate(pairs, cf, mc)
            for cf in args.conf_floors for mc in args.min_chars]

    out = cfg.path("paths.results") / "correction_gate_calibration.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) + ["shrink_limit", "growth_limit", "git_commit", "ground_truth"]
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({**r, "shrink_limit": SHRINK_LIMIT, "growth_limit": GROWTH_LIMIT,
                             "git_commit": git_commit(short=True),
                             "ground_truth": "NOT_AVAILABLE: damage proxies only, "
                                             "no hand transcriptions in eval/ocr_gold/"})

    print(f"\ncorrected lines on disk: {len(pairs):,}")
    print("(the ungated population -- every OCR line below "
          f"correct.apply_below_conf={cfg.get('correct.apply_below_conf')})\n")
    print(f"{'conf>=':>7} {'len>=':>6} {'lines':>7} {'kept':>6} "
          f"{'changed':>8} {'shrink':>7} {'grew':>6} {'empty':>6}")
    for r in rows:
        if r["lines"] == 0:
            continue
        print(f"{r['conf_floor']:>7.0f} {r['min_chars']:>6} {r['lines']:>7,} "
              f"{r['share_of_current']:>5.0%} {r['change_rate']:>8.1%} "
              f"{r['severe_shrink_rate']:>7.1%} {r['severe_growth_rate']:>6.1%} "
              f"{r['emptied']:>6,}")

    print(f"\nshrink = lost >={SHRINK_LIMIT:.0%} of characters; "
          f"grew = gained >={GROWTH_LIMIT:.0%}")
    print("Both are damage proxies, not quality. Neither says a correction was")
    print("correct -- only that it was or was not destructive. CER against")
    print("eval/ocr_gold/ is what settles quality, and it is not available yet.")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
