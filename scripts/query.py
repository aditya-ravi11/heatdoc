#!/usr/bin/env python
"""Query the index from the command line and inspect the retrieval trail.

This is the Phase 2 deliverable: retrieval only, no generation. It exists so
that retrieval quality can be judged on its own, before an LLM is in the loop
to paper over a bad candidate set. Every score in the trail is printed --
dense rank, BM25 rank, fused score, cross-encoder score, and whether the OCR
confidence gate fired -- because when an answer is wrong later, the first
question is always whether the evidence was ever retrieved at all.

Examples:
    python scripts/query.py "What temperature triggers a red alert in Ahmedabad?"
    python scripts/query.py "heat stroke first aid" --mode bm25 --k 5
    python scripts/query.py "yellow alert threshold" --no-rerank --show-text
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import Config, set_global_seeds
from core.index import load_index
from core.logging_utils import get_logger, setup_logging, summarize_timings
from core.retrieve import retrieve

log = get_logger(__name__)


def format_result(rank: int, r, show_text: bool, width: int = 96) -> str:
    """Render one retrieved chunk as a human-readable block."""
    gate = " [conf-gated]" if r.conf_penalised else ""
    trail = []
    if r.dense_rank is not None:
        trail.append(f"dense#{r.dense_rank}({r.dense_score:.3f})")
    if r.bm25_rank is not None:
        trail.append(f"bm25#{r.bm25_rank}({r.bm25_score:.2f})")
    if r.rrf_score is not None:
        trail.append(f"rrf={r.rrf_score:.4f}")
    if r.rerank_score is not None:
        trail.append(f"ce={r.rerank_score:.3f}")

    head = (f"{rank:>2}. {r.chunk.doc_id} p{r.chunk.page_number}  "
            f"score={r.score:.4f}{gate}")
    meta = (f"    {r.chunk.route.value:<10} conf mean={r.chunk.mean_conf:.1f} min={r.chunk.min_conf:.1f}  "
            f"tokens={r.chunk.token_count}  {' '.join(trail)}")
    lines = [head, meta]
    if r.chunk.heading:
        lines.append(f"    heading: {r.chunk.heading[:width]}")
    body = r.chunk.text if show_text else r.chunk.text[:280].replace("\n", " ")
    if show_text:
        lines.extend("    " + ln for ln in body.splitlines())
    else:
        lines.append(f"    {body}{'...' if len(r.chunk.text) > 280 else ''}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query", help="The question to retrieve evidence for")
    parser.add_argument("--config", default=None, help="Base config file (default: configs/default.yaml)")
    parser.add_argument("--overlay", action="append", default=[], help="Ablation overlay config; repeatable")
    parser.add_argument("--k", type=int, default=None, help="Results to show (default retrieve.top_k)")
    parser.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default=None)
    parser.add_argument("--no-rerank", action="store_true", help="Disable the cross-encoder stage")
    parser.add_argument("--no-gate", action="store_true", help="Disable the OCR confidence gate")
    parser.add_argument("--show-text", action="store_true", help="Print full chunk text, not a preview")
    parser.add_argument("--json", action="store_true", help="Emit the raw result payload as JSON")
    parser.add_argument("--human-logs", action="store_true")
    parser.add_argument("--quiet", action="store_true", help="Suppress pipeline logs")
    args = parser.parse_args(argv)

    cfg = Config.load(args.config, overlays=args.overlay)
    if args.mode:
        cfg = cfg.with_override("retrieve.mode", args.mode)
    if args.no_rerank:
        cfg = cfg.with_override("retrieve.rerank.enabled", False)
    if args.no_gate:
        cfg = cfg.with_override("retrieve.confidence_gate.enabled", False)

    setup_logging(level="WARNING" if args.quiet else cfg.get("logging.level", "INFO"),
                  as_json=not args.human_logs, log_file=cfg.get("logging.file", None))
    set_global_seeds(int(cfg.get("seed", 42)))

    try:
        index = load_index(cfg)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    results = retrieve(args.query, cfg, index=index, top_k=args.k)

    if args.json:
        print(json.dumps({"query": args.query, "mode": cfg.get("retrieve.mode"),
                          "results": [r.to_dict() for r in results],
                          "timings_ms": summarize_timings()}, indent=2))
        return 0

    print(f"\nquery: {args.query}")
    print(f"mode={cfg.get('retrieve.mode')} rerank={cfg.get('retrieve.rerank.enabled')} "
          f"gate={cfg.get('retrieve.confidence_gate.enabled')} corpus={len(index)} chunks\n")
    if not results:
        print("no results.")
        return 0
    for i, r in enumerate(results, start=1):
        print(format_result(i, r, args.show_text))
        print()

    timings = summarize_timings()
    if timings and not args.quiet:
        parts = [f"{stage}={vals['median_ms']:.0f}ms" for stage, vals in timings.items()]
        print("timings: " + "  ".join(parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
