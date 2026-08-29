#!/usr/bin/env python
"""Ask a question, or draft an advisory, from the command line.

Exercises the complete path -- retrieve, generate, verify, abstain -- and
prints the citation and verification trail rather than only the answer text,
because the answer alone does not show whether the system had grounds for it.

Examples:
    python scripts/ask.py "What is the heat wave criterion for coastal areas?"
    python scripts/ask.py "Who won the 2019 cricket world cup?"          # expect abstention
    python scripts/ask.py --advisory --district Ahmedabad --temp 44
    python scripts/ask.py "..." --overlay configs/ablations/no_verify.yaml --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.advisory import ask, draft_advisory
from core.config import Config, set_global_seeds
from core.generate import Answer
from core.index import load_index
from core.llm import LLMError, get_backend
from core.logging_utils import get_logger, setup_logging

log = get_logger(__name__)


def render(answer: Answer) -> str:
    """Format an answer, its citations, and its verification trail."""
    lines: list[str] = []
    if answer.abstained:
        code = answer.abstain_reason.value if answer.abstain_reason else "unknown"
        lines.append(f"ABSTAINED ({code})")
        lines.append(f"  reason: {answer.reason}")
    else:
        lines.append("ANSWER")
        lines.append(f"  {answer.answer}")
        lines.append("")
        lines.append("CLAIMS")
        for c in answer.claims:
            lines.append(f"  - {c.text}")
            lines.append(f"    cites: {c.evidence_ids}")
        lines.append("")
        lines.append("CITATIONS")
        for c in answer.citations:
            flag = f" [{c.route}, conf {c.mean_conf:.0f}%/{c.min_conf:.0f}%]"
            box = c.bbox
            lines.append(f"  [{c.evidence_id}] {c.doc_id} p{c.page_number}{flag}")
            lines.append(f"      bbox({box['space']}): "
                         f"{box['x0']:.0f},{box['y0']:.0f} -> {box['x1']:.0f},{box['y1']:.0f}")

    v = answer.verification
    if v:
        lines.append("")
        if not v.get("enabled", True):
            lines.append(f"VERIFICATION: disabled ({v.get('skipped', '')})")
        elif "claims_in" in v:
            lines.append(f"VERIFICATION: {v.get('action', '?')} -- "
                         f"{v.get('claims_supported', 0)}/{v.get('claims_in', 0)} claims supported")
            for verdict in v.get("verdicts", []):
                if not verdict["supported"]:
                    lines.append(f"  rejected: {verdict['text'][:90]}")
                    lines.append(f"            {verdict['reason']}")

    if answer.evidence:
        lines.append("")
        lines.append(f"EVIDENCE CONSIDERED: {len(answer.evidence)} chunks, "
                     f"top score {answer.evidence[0].score:.3f}")
    if answer.timings_ms:
        lines.append("TIMINGS: " + "  ".join(f"{k}={v:.0f}ms" for k, v in answer.timings_ms.items()))
    if answer.schema_retries:
        lines.append(f"SCHEMA RETRIES: {answer.schema_retries}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?", help="Question to answer")
    parser.add_argument("--advisory", action="store_true", help="Draft an advisory instead")
    parser.add_argument("--district", default=None, help="District, with --advisory")
    parser.add_argument("--temp", type=float, default=None, help="Forecast max temp C, with --advisory")
    parser.add_argument("--config", default=None, help="Base config file")
    parser.add_argument("--overlay", action="append", default=[], help="Ablation overlay; repeatable")
    parser.add_argument("--backend", choices=["ollama", "groq"], default=None)
    parser.add_argument("--k", type=int, default=None, help="Retrieval depth")
    parser.add_argument("--no-verify", action="store_true", help="Disable verification (Ablation 5)")
    parser.add_argument("--json", action="store_true", help="Emit the full payload as JSON")
    parser.add_argument("--human-logs", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if args.advisory and (args.district is None or args.temp is None):
        parser.error("--advisory requires --district and --temp")
    if not args.advisory and not args.question:
        parser.error("provide a question, or use --advisory --district X --temp N")

    cfg = Config.load(args.config, overlays=args.overlay)
    if args.backend:
        cfg = cfg.with_override("llm.backend", args.backend)
    if args.no_verify:
        cfg = cfg.with_override("verify.enabled", False)
        cfg = cfg.with_override("verify.abstain.enabled", False)

    setup_logging(level="WARNING" if args.quiet else cfg.get("logging.level", "INFO"),
                  as_json=not args.human_logs, log_file=cfg.get("logging.file", None))
    set_global_seeds(int(cfg.get("seed", 42)))

    try:
        backend = get_backend(cfg)
        backend.health()
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    try:
        index = load_index(cfg)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.advisory:
        answer = draft_advisory(args.district, args.temp, cfg, index=index, backend=backend)
        header = f"advisory: {args.district} at {args.temp:g}C"
    else:
        answer = ask(args.question, cfg, index=index, backend=backend, top_k=args.k)
        header = f"question: {args.question}"

    if args.json:
        print(json.dumps(answer.to_dict(), indent=2))
        return 0

    print(f"\n{header}\n")
    print(render(answer))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
