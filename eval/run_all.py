"""Run every evaluation configuration and write the results the paper needs.

    python -m eval.run_all

Writes ``results/metrics.csv`` (per question, per configuration),
``results/ablations.csv`` (one row per configuration) and figures into
``results/figures/``. Every row carries the config hash, the git commit, the
seed, and the identity of both the answering model and the judge.

**One factor at a time, not a full factorial.** The six ablations crossed would
be hundreds of configurations; each generation arm costs roughly 20 s per
question on local llama3.2:3b, so a factorial would run for days. Each arm here
changes one thing against a fixed baseline, which is what the paper's claims
actually need.

**Retrieval-only arms skip the LLM entirely.** Ablations 1, 3 and 4 change what
is retrieved, not what is generated, so their retrieval metrics are computed
without a single generation call. That is the difference between a sweep of
minutes and one of hours, and it is why ``--quick`` is viable at all.

Nothing here invents a number. A configuration that cannot run -- the Groq arm
with no API key, CER with no hand-transcribed pages, correction with no trained
weights -- is recorded as ``SKIPPED`` with the reason, never imputed.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import core  # noqa: F401  -- pins OpenMP before torch/faiss load
from core.advisory import ask
from core.config import REPO_ROOT, Config, git_commit, set_global_seeds
from core.correct import weights_available
from core.index import load_index
from core.llm import LLMError, get_backend, groq_available
from core.logging_utils import get_logger, reset_timings, setup_logging
from core.retrieve import retrieve
from eval import metrics as M

log = get_logger(__name__)


@dataclass
class Arm:
    """One configuration to evaluate.

    Attributes:
        needs_generation: False for arms that only change retrieval. Those are
            scored on retrieval metrics alone and never call the LLM.
        ablation: Which numbered ablation from the brief this arm belongs to.
    """

    name: str
    ablation: str
    overlays: list[str] = field(default_factory=list)
    overrides: dict[str, Any] = field(default_factory=dict)
    needs_generation: bool = True
    note: str = ""

    def build(self, base: str | None) -> Config:
        """Resolve this arm's configuration."""
        cfg = Config.load(base, overlays=self.overlays)
        for dotted, value in self.overrides.items():
            cfg = cfg.with_override(dotted, value)
        return cfg


A = "configs/ablations"

# Retrieval-only arms: Ablations 3 and 4. No LLM call.
RETRIEVAL_ARMS: list[Arm] = [
    Arm("retrieval_dense_only", "3_retrieval", [f"{A}/retrieval_dense_only.yaml"],
        needs_generation=False, note="bi-encoder alone"),
    Arm("retrieval_bm25_only", "3_retrieval", [f"{A}/retrieval_bm25_only.yaml"],
        needs_generation=False, note="lexical alone"),
    Arm("retrieval_hybrid_no_rerank", "3_retrieval", [f"{A}/retrieval_hybrid_no_rerank.yaml"],
        needs_generation=False, note="RRF fusion, no cross-encoder"),
    Arm("retrieval_hybrid_rerank", "3_retrieval", [f"{A}/retrieval_hybrid_rerank.yaml"],
        needs_generation=False, note="full stack (baseline)"),
    Arm("no_confidence_gate", "4_confidence_gate", [f"{A}/no_confidence_gate.yaml"],
        needs_generation=False, note="OCR confidence gate off"),
    Arm("confidence_gate_on", "4_confidence_gate", [],
        needs_generation=False, note="OCR confidence gate on (baseline)"),
]

# Generation arms: Ablations 2, 5 and 6.
GENERATION_ARMS: list[Arm] = [
    Arm("baseline", "0_baseline", [], note="default configuration"),
    Arm("no_verify", "5_verification", [f"{A}/no_verify.yaml"],
        note="verification and abstention off"),
    Arm("verify_strict_abstain", "5_verification", [f"{A}/verify_strict_abstain.yaml"],
        note="withhold the answer instead of stripping the claim"),
    Arm("raw_ocr_text", "2_ocr_correction", [f"{A}/raw_ocr_text.yaml"],
        note="index raw OCR instead of corrected text"),
    Arm("llm_groq", "6_llm_backend", [f"{A}/llm_groq.yaml"],
        note="hosted larger model"),
]


def preflight(arm: Arm, cfg: Config) -> str | None:
    """Return a skip reason, or ``None`` if the arm can run.

    Checked before any work so a sweep does not fail halfway with a partial
    results file.
    """
    if arm.name == "llm_groq" and not groq_available(cfg):
        return "SKIPPED: no GROQ_API_KEY"
    if arm.name == "raw_ocr_text":
        if not weights_available(cfg):
            return ("SKIPPED: no trained corrector at models/ocr_corrector, so corrected and raw "
                    "text are identical and the comparison is vacuous")
        # This arm is only meaningful against an index built from raw OCR text.
        # ``chunk.use_corrected_text`` is read by the chunker at build time, so
        # an arm pointed at the corrected index reproduces the baseline exactly
        # -- same chunks, same retrieval, and at temperature 0 the same
        # generations -- while reporting under its own config hash. That is a
        # fabricated null result, so refuse to produce it.
        index_dir = cfg.path("paths.index")
        default_index = Config.load(None).path("paths.index")
        if index_dir == default_index:
            return ("SKIPPED: arm shares the default index directory, so it would re-run the "
                    "baseline under a different config hash; set paths.index in the overlay")
        if not (index_dir / "index_manifest.json").exists():
            return (f"SKIPPED: no raw-text index at {index_dir}; build it with "
                    f"python scripts/build_index.py --overlay configs/ablations/raw_ocr_text.yaml")
    if arm.needs_generation:
        try:
            get_backend(cfg).health()
        except LLMError as exc:
            return f"SKIPPED: {str(exc).splitlines()[0]}"
    return None


def evaluate_retrieval(arm: Arm, cfg: Config, gold: Sequence[M.GoldItem],
                       index: Any) -> list[dict[str, Any]]:
    """Score one retrieval-only arm. No generation."""
    rows: list[dict[str, Any]] = []
    top_k = max(int(cfg.get("retrieve.top_k", 10)), 10)
    for item in gold:
        started = time.perf_counter()
        results = retrieve(item.question, cfg, index=index, top_k=top_k)
        latency = (time.perf_counter() - started) * 1000.0
        rank = M.rank_of_first_hit(item, results) if item.answerable else None
        rows.append({
            "arm": arm.name, "ablation": arm.ablation, "item_id": item.id,
            "type": item.type, "answerable": item.answerable,
            "first_hit_rank": rank,
            "corpus_similarity": results[0].corpus_similarity if results else None,
            "top_score": results[0].score if results else None,
            "top_route": results[0].chunk.route.value if results else None,
            "top_mean_conf": results[0].chunk.mean_conf if results else None,
            "n_ocr_in_top10": sum(1 for r in results[:10] if r.chunk.route.value == "ocr"),
            "retrieve_ms": latency,
            "generated": False,
        })
    return rows


def evaluate_generation(arm: Arm, cfg: Config, gold: Sequence[M.GoldItem], index: Any,
                        judge: bool, progress: bool = True) -> list[dict[str, Any]]:
    """Score one generation arm end to end."""
    rows: list[dict[str, Any]] = []
    backend = get_backend(cfg)
    judge_backend = None
    if judge:
        try:
            judge_backend = get_backend(cfg, name=str(cfg.get("eval.judge.backend", "ollama")))
            judge_backend.health()
        except LLMError as exc:
            log.warning("judge unavailable; faithfulness will be blank",
                        extra={"error": str(exc)})
            judge_backend = None

    for i, item in enumerate(gold, start=1):
        if progress:
            print(f"    [{i:>2}/{len(gold)}] {item.id} ...", end="", flush=True)
        started = time.perf_counter()
        try:
            answer = ask(item.question, cfg, index=index, backend=backend)
        except Exception as exc:  # noqa: BLE001 - one bad item must not void the sweep
            log.error("item failed", extra={"item": item.id, "error": str(exc),
                                            "traceback": traceback.format_exc()[-800:]})
            rows.append({"arm": arm.name, "ablation": arm.ablation, "item_id": item.id,
                         "type": item.type, "answerable": item.answerable,
                         "error": str(exc), "generated": True})
            if progress:
                print(" ERROR")
            continue
        total_ms = (time.perf_counter() - started) * 1000.0

        results = answer.evidence
        rank = M.rank_of_first_hit(item, results) if item.answerable else None
        judged: dict[str, Any] = {}
        if judge_backend is not None and item.answerable:
            judged = M.judge_faithfulness(item, answer, cfg, backend=judge_backend)

        row: dict[str, Any] = {
            "arm": arm.name, "ablation": arm.ablation, "item_id": item.id,
            "type": item.type, "answerable": item.answerable,
            "abstained": answer.abstained,
            "abstain_reason": answer.abstain_reason.value if answer.abstain_reason else None,
            "answer": answer.answer,
            "n_claims": len(answer.claims),
            "n_citations": len(answer.citations),
            "first_hit_rank": rank,
            "numeric_match": M.numeric_match(item, answer.answer),
            "fuzzy_match": (M.fuzzy_match(item.expected_answer, answer.answer,
                                          float(cfg.get("eval.fuzzy_match_threshold", 85)))
                            if item.answerable and item.expected_answer else None),
            "content_recall": (M.content_recall(item.expected_answer, answer.answer)
                               if item.answerable and item.expected_answer else None),
            "citation_precision": M.citation_precision(answer),
            "citation_page_precision": (M.citation_page_precision(item, answer)
                                        if item.answerable else None),
            "schema_retries": answer.schema_retries,
            "corpus_similarity": results[0].corpus_similarity if results else None,
            "verification_action": (answer.verification or {}).get("action"),
            "claims_supported": (answer.verification or {}).get("claims_supported"),
            "claims_unsupported": (answer.verification or {}).get("claims_unsupported"),
            "faithful": judged.get("faithful"),
            "judge_backend": judged.get("judge_backend"),
            "judge_model": judged.get("judge_model"),
            "judge_self_graded": judged.get("judge_self_graded"),
            "retrieve_ms": answer.timings_ms.get("retrieve"),
            "generate_ms": answer.timings_ms.get("generate.llm"),
            "verify_ms": answer.timings_ms.get("verify"),
            "total_ms": total_ms,
            "generated": True,
        }
        if answer.llm:
            row.update(answer.llm.provenance())
        rows.append(row)
        if progress:
            state = "abstained" if answer.abstained else f"{len(answer.citations)} cites"
            print(f" {state}, {total_ms/1000:.1f}s")
    return rows


def aggregate(arm: Arm, rows: Sequence[dict[str, Any]], cfg: Config,
              skip_reason: str | None = None) -> dict[str, Any]:
    """Collapse per-question rows into one ablation row."""
    seed = int(cfg.get("seed", 42))
    summary: dict[str, Any] = {
        "arm": arm.name, "ablation": arm.ablation, "note": arm.note,
        "status": skip_reason or "ok",
        "n_items": len(rows),
        "config_hash": cfg.config_hash,
        "git_commit": git_commit(short=True),
        "seed": seed,
        "retrieve_mode": cfg.get("retrieve.mode"),
        "rerank": cfg.get("retrieve.rerank.enabled"),
        "confidence_gate": cfg.get("retrieve.confidence_gate.enabled"),
        "verify_enabled": cfg.get("verify.enabled"),
        "abstain_enabled": cfg.get("verify.abstain.enabled"),
        "use_corrected_text": cfg.get("chunk.use_corrected_text"),
        "llm_backend": cfg.get("llm.backend"),
        "embedding_model": cfg.get("index.embedding_model"),
    }
    if skip_reason:
        return summary

    answerable = [r for r in rows if r.get("answerable")]
    ranks = [r.get("first_hit_rank") for r in answerable]
    for k in cfg.get("eval.recall_at", [1, 5, 10]):
        summary[f"recall_at_{k}"] = M.recall_at_k(ranks, int(k))
    summary["mrr"] = M.mean_reciprocal_rank(ranks)
    summary["n_answerable"] = len(answerable)

    if any(r.get("generated") for r in rows):
        counts = M.AbstentionCounts()
        for r in rows:
            if "abstained" in r:
                counts.update(bool(r["answerable"]), bool(r["abstained"]))
        summary.update(counts.to_dict())

        for key in ("numeric_match", "fuzzy_match", "content_recall",
                    "citation_precision", "citation_page_precision", "faithful"):
            stats = M.summarise([r.get(key) for r in rows], seed=seed)
            summary[f"{key}_mean"] = stats["mean"]
            summary[f"{key}_n"] = stats["n"]
            summary[f"{key}_ci_low"] = stats["ci_low"]
            summary[f"{key}_ci_high"] = stats["ci_high"]

        judges = {r.get("judge_model") for r in rows if r.get("judge_model")}
        summary["judge_model"] = ";".join(sorted(j for j in judges if j)) or None
        summary["judge_self_graded"] = any(r.get("judge_self_graded") for r in rows)
        summary["schema_retries_total"] = sum(int(r.get("schema_retries") or 0) for r in rows)

    for stage in ("retrieve_ms", "generate_ms", "verify_ms", "total_ms"):
        values = [r[stage] for r in rows if r.get(stage) is not None]
        stats = M.percentile_latency(values)
        summary[f"{stage}_median"] = stats["median_ms"]
        summary[f"{stage}_p95"] = stats["p95_ms"]
    return summary


def evaluate_ocr(cfg: Config) -> dict[str, Any]:
    """CER and WER on the hand-transcribed pages, before and after correction.

    Returns ``NOT_AVAILABLE`` when no transcriptions exist. The synthetic
    held-out set is deliberately not substituted here: a corrector scored
    against the noise generator that trained it measures self-consistency.
    """
    gold_dir = cfg.path("eval.ocr_gold_dir") if "eval.ocr_gold_dir" in cfg else \
        REPO_ROOT / "eval/ocr_gold"
    pages = M.load_ocr_gold(gold_dir)
    if not pages:
        return {
            "status": "NOT_AVAILABLE",
            "reason": (f"no hand-transcribed pages in {gold_dir}. Run "
                       f"scripts/pick_ocr_gold.py to choose the 20 pages, transcribe them, "
                       f"then re-run. Synthetic noise is NOT substituted here."),
            "n_pages": 0,
        }

    from core.store import load_doc

    raw_cer, raw_wer, cor_cer, cor_wer = [], [], [], []
    corrector_present = weights_available(cfg)
    for (doc_id, page_number), truth in sorted(pages.items()):
        doc = load_doc(cfg, doc_id)
        if doc is None or page_number > len(doc.pages):
            log.warning("OCR gold page not in corpus", extra={"doc_id": doc_id, "page": page_number})
            continue
        page = doc.pages[page_number - 1]
        raw_text = "\n".join(ln.text for b in page.blocks for ln in b.lines)
        cor_text = "\n".join((ln.corrected_text or ln.text) for b in page.blocks for ln in b.lines)
        raw_cer.append(M.character_error_rate(truth, raw_text))
        raw_wer.append(M.word_error_rate(truth, raw_text))
        if corrector_present:
            cor_cer.append(M.character_error_rate(truth, cor_text))
            cor_wer.append(M.word_error_rate(truth, cor_text))

    out: dict[str, Any] = {
        "status": "ok", "n_pages": len(raw_cer), "source": "hand_transcribed",
        "cer_raw_mean": float(np.mean(raw_cer)) if raw_cer else None,
        "wer_raw_mean": float(np.mean(raw_wer)) if raw_wer else None,
    }
    if corrector_present and cor_cer:
        out.update({
            "cer_corrected_mean": float(np.mean(cor_cer)),
            "wer_corrected_mean": float(np.mean(cor_wer)),
            "cer_delta": float(np.mean(cor_cer) - np.mean(raw_cer)),
            "wer_delta": float(np.mean(cor_wer) - np.mean(raw_wer)),
        })
    else:
        out["corrected"] = "NOT_AVAILABLE: no trained corrector at models/ocr_corrector"
    return out


def write_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    """Write rows as CSV with the union of all keys as the header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--only", default=None, help="Run only arms whose name contains this")
    parser.add_argument("--quick", action="store_true",
                        help="Retrieval arms only; no LLM calls at all")
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM-as-judge scoring")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--human-logs", action="store_true")
    args = parser.parse_args(argv)

    base_cfg = Config.load(args.config)
    setup_logging(level=base_cfg.get("logging.level", "INFO"), as_json=not args.human_logs,
                  log_file=base_cfg.get("logging.file", None))
    set_global_seeds(int(base_cfg.get("seed", 42)))

    gold = M.load_gold(base_cfg.path("eval.gold_file"))
    n_answerable = sum(1 for g in gold if g.answerable)
    print(f"\ngold set: {len(gold)} questions ({n_answerable} answerable, "
          f"{len(gold) - n_answerable} unanswerable)")
    by_type: dict[str, int] = {}
    for g in gold:
        by_type[g.type] = by_type.get(g.type, 0) + 1
    print(f"by type: {by_type}")

    # Keyed by resolved index directory, not by arm: nine of the ten arms share
    # the default index and reloading it per arm would cost minutes for nothing.
    # But an arm that overrides paths.index MUST get its own, which is the whole
    # of Ablation 2 -- chunk.use_corrected_text is consumed by the chunker at
    # build time, so an arm handed the default index silently re-runs the
    # baseline. Loading once and passing the object to every arm is what made
    # that failure invisible: the config hash differed while the data did not.
    _indexes: dict[Path, Any] = {}

    def index_for(cfg: Config) -> Any:
        path = cfg.path("paths.index")
        if path not in _indexes:
            _indexes[path] = load_index(cfg)
        return _indexes[path]

    try:
        index = index_for(base_cfg)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"index: {len(index)} chunks\n")

    arms = list(RETRIEVAL_ARMS) + ([] if args.quick else list(GENERATION_ARMS))
    if args.only:
        arms = [a for a in arms if args.only.lower() in a.name.lower()]
    if not arms:
        print("no arms selected", file=sys.stderr)
        return 1

    per_item: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    started_all = time.perf_counter()

    for arm in arms:
        cfg = arm.build(args.config)
        skip = preflight(arm, cfg)
        if skip:
            print(f"[{arm.name}] {skip}")
            summaries.append(aggregate(arm, [], cfg, skip_reason=skip))
            continue

        print(f"[{arm.name}] {arm.note} ({'retrieval only' if not arm.needs_generation else 'generation'})")
        reset_timings()
        started = time.perf_counter()
        arm_index = index_for(cfg)
        # Check the DATA, not the config. The first version of this guard
        # compared paths.index against the default and passed -- the overlay
        # did change the path -- while run_all went on handing every arm one
        # index object loaded from the base config. The config hash differed,
        # the numbers were byte-identical, and the arm looked like a null
        # result. Only an identity check on the loaded index catches that.
        if arm.name == "raw_ocr_text" and arm_index is index:
            raise RuntimeError(
                "raw_ocr_text was handed the default index; Ablation 2 would "
                "report the baseline under a different config hash")
        if arm_index is not index:
            print(f"    using its own index at {cfg.path('paths.index')} "
                  f"({len(arm_index)} chunks)")
        if arm.needs_generation:
            rows = evaluate_generation(arm, cfg, gold, arm_index, judge=not args.no_judge)
        else:
            rows = evaluate_retrieval(arm, cfg, gold, arm_index)
        elapsed = time.perf_counter() - started
        per_item.extend(rows)
        summary = aggregate(arm, rows, cfg)
        summary["wall_clock_s"] = round(elapsed, 1)
        summaries.append(summary)
        print(f"    recall@1={summary.get('recall_at_1', 0):.2f} "
              f"recall@5={summary.get('recall_at_5', 0):.2f} "
              f"mrr={summary.get('mrr', 0):.3f}  ({elapsed:.1f}s)")

    results_dir = base_cfg.path("paths.results")
    write_csv(per_item, results_dir / "metrics.csv")
    write_csv(summaries, results_dir / "ablations.csv")

    ocr = evaluate_ocr(base_cfg)
    (results_dir / "ocr_metrics.json").write_text(json.dumps(ocr, indent=2))

    run_card = {
        "git_commit": git_commit(),
        "seed": int(base_cfg.get("seed", 42)),
        "gold_items": len(gold),
        "answerable": n_answerable,
        "by_type": by_type,
        "index_chunks": len(index),
        "arms_run": [s["arm"] for s in summaries if s["status"] == "ok"],
        "arms_skipped": {s["arm"]: s["status"] for s in summaries if s["status"] != "ok"},
        "ocr": ocr,
        "wall_clock_s": round(time.perf_counter() - started_all, 1),
        "config": base_cfg.as_dict(),
    }
    (results_dir / "run_card.json").write_text(json.dumps(run_card, indent=2, default=str))

    if not args.no_figures:
        try:
            from eval.figures import build_all
            made = build_all(base_cfg)
            print(f"\nfigures: {len(made)} written to {results_dir / 'figures'}")
        except Exception as exc:  # noqa: BLE001 - figures must not void the metrics
            log.error("figure generation failed", extra={"error": str(exc)})
            print(f"\nfigures failed ({exc}); metrics are still written", file=sys.stderr)

    print(f"\nwrote {results_dir/'metrics.csv'} ({len(per_item)} rows)")
    print(f"wrote {results_dir/'ablations.csv'} ({len(summaries)} arms)")
    print(f"wrote {results_dir/'ocr_metrics.json'} (status: {ocr['status']})")
    print(f"total wall clock: {run_card['wall_clock_s']}s")
    skipped = run_card["arms_skipped"]
    if skipped:
        print("\nskipped arms (no numbers invented for these):")
        for name, reason in skipped.items():
            print(f"  {name}: {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
