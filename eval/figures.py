"""Figures for the paper, generated from the results CSVs.

Reads only ``results/metrics.csv`` and ``results/ablations.csv``, so figures can
be regenerated without re-running the sweep. Each figure is skipped, with a
logged reason, when the data behind it is absent -- an empty axis labelled
"no data" is more honest than a plot of nothing, and far more honest than a
plot of placeholder values.

Every figure carries the git commit in its caption so a plot in the paper can be
traced back to the run that produced it.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from core.config import Config, git_commit
from core.logging_utils import get_logger

log = get_logger(__name__)

# Matplotlib without a display.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = {
    "primary": "#1f4e79",
    "secondary": "#e07b39",
    "muted": "#9aa5b1",
    "good": "#2e7d5b",
    "bad": "#b3423a",
}


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def _f(row: dict[str, Any], key: str) -> float | None:
    """Parse a float cell, treating blanks and non-numerics as missing."""
    raw = row.get(key, "")
    if raw is None or raw == "":
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _b(row: dict[str, Any], key: str) -> bool:
    return str(row.get(key, "")).strip().lower() in ("true", "1", "yes")


def _finish(fig, path: Path, caption: str) -> Path:
    fig.text(0.005, 0.005, f"HeatDoc · commit {git_commit(short=True)} · {caption}",
             fontsize=6, color=PALETTE["muted"])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    log.info("figure written", extra={"path": str(path)})
    return path


def fig_retrieval_curves(ablations: list[dict], out: Path) -> Path | None:
    """Recall@k across the retrieval ablation arms."""
    rows = [r for r in ablations
            if r.get("ablation") in ("3_retrieval", "4_confidence_gate") and r.get("status") == "ok"]
    if not rows:
        log.warning("no retrieval arms in ablations.csv; skipping retrieval curves")
        return None

    ks = [1, 5, 10]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    cmap = plt.get_cmap("tab10")
    # Arms with identical recall draw on top of each other, and on this corpus
    # three of them do -- hybrid+rerank, gate on, and gate off coincide exactly,
    # which is itself the Ablation 4 result. Plotted plainly the last one drawn
    # hides the other two and a reader cannot tell they were measured. Give each
    # coincident arm its own dash pattern and nudge its markers apart so the
    # overlap is visible AS overlap.
    seen: dict[tuple, int] = {}
    dashes = [(None, None), (5, 2), (1, 2), (6, 2, 1, 2)]
    for i, row in enumerate(rows):
        ys = [_f(row, f"recall_at_{k}") for k in ks]
        if all(y is None for y in ys):
            continue
        key = tuple(round(y, 6) if y is not None else None for y in ys)
        dup = seen.get(key, 0)
        seen[key] = dup + 1
        on, off = dashes[dup % len(dashes)][:2]
        ax.plot([k * (1 + 0.012 * dup) for k in ks], [y or 0.0 for y in ys],
                marker=["o", "s", "^", "D"][dup % 4], markersize=6 - dup,
                linewidth=2.0 if dup == 0 else 1.6,
                dashes=[on, off] if on else [],
                label=row["arm"] + ("" if dup == 0 else "  (identical)"),
                color=cmap(i % 10), alpha=1.0 if dup == 0 else 0.9)
    ax.set_xlabel("k")
    ax.set_ylabel("recall@k")
    ax.set_xticks(ks)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.25)
    ax.set_title("Retrieval recall by configuration")
    ax.legend(fontsize=7)

    names = [r["arm"] for r in rows]
    mrrs = [_f(r, "mrr") or 0.0 for r in rows]
    ax2.barh(names, mrrs, color=PALETTE["primary"])
    ax2.set_xlabel("MRR")
    ax2.set_xlim(0, 1.0)
    ax2.invert_yaxis()
    ax2.grid(alpha=0.25, axis="x")
    ax2.set_title("Mean reciprocal rank")
    ax2.tick_params(labelsize=8)

    n = rows[0].get("n_answerable", "?")
    fig.suptitle(f"Ablations 3 and 4: retrieval (n={n} answerable questions)", fontsize=11)
    fig.tight_layout()
    return _finish(fig, out / "retrieval_curves.png",
                   "recall@k and MRR against gold source pages")


def fig_confidence_vs_accuracy(per_item: list[dict], out: Path) -> Path | None:
    """Does OCR confidence predict whether the answer is right?"""
    rows = [r for r in per_item if _b(r, "generated") and _b(r, "answerable")]
    points = [(c, a) for r in rows
              if (c := _f(r, "top_mean_conf")) is not None
              and (a := (_f(r, "numeric_match") if _f(r, "numeric_match") is not None
                         else _f(r, "content_recall"))) is not None]
    if len(points) < 4:
        # top_mean_conf is only recorded on retrieval arms; fall back to those.
        rows = [r for r in per_item if _b(r, "answerable")]
        points = [(c, 1.0 if (rk := _f(r, "first_hit_rank")) and rk <= 5 else 0.0)
                  for r in rows if (c := _f(r, "top_mean_conf")) is not None]
    if len(points) < 4:
        log.warning("not enough confidence/accuracy pairs; skipping figure")
        return None

    conf = np.array([p[0] for p in points])
    acc = np.array([p[1] for p in points])

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.scatter(conf, acc, alpha=0.55, s=34, color=PALETTE["primary"], edgecolor="white",
               linewidth=0.5, label="questions")

    edges = [0, 60, 75, 88, 95, 101]
    centres, means, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf >= lo) & (conf < hi)
        if mask.sum() >= 2:
            centres.append((lo + min(hi, 100)) / 2)
            means.append(float(acc[mask].mean()))
            ns.append(int(mask.sum()))
    if centres:
        ax.plot(centres, means, marker="s", color=PALETTE["secondary"], linewidth=2,
                label="binned mean")
        for x, y, n in zip(centres, means, ns):
            ax.annotate(f"n={n}", (x, y), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=7, color=PALETTE["muted"])

    ax.set_xlabel("mean OCR confidence of top-ranked chunk (%)")
    ax.set_ylabel("answer score")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.25)
    ax.set_title(f"OCR confidence against answer quality (n={len(points)})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _finish(fig, out / "confidence_vs_accuracy.png",
                   "does OCR confidence predict answer quality")


def fig_cer_before_after(ocr: dict, out: Path) -> Path | None:
    """CER and WER before and after correction, on hand-transcribed pages."""
    fig, ax = plt.subplots(figsize=(6.5, 4.2))

    if ocr.get("status") != "ok":
        ax.text(0.5, 0.55, "NOT AVAILABLE", ha="center", va="center",
                fontsize=15, color=PALETTE["bad"], transform=ax.transAxes)
        ax.text(0.5, 0.38,
                "No hand-transcribed pages yet.\n"
                "Run scripts/pick_ocr_gold.py, transcribe the 20 pages,\n"
                "then re-run python -m eval.run_all.\n\n"
                "Synthetic noise is deliberately not substituted here.",
                ha="center", va="center", fontsize=8, color=PALETTE["muted"],
                transform=ax.transAxes)
        ax.set_axis_off()
        ax.set_title("OCR error rate before and after correction")
        fig.tight_layout()
        return _finish(fig, out / "cer_before_after.png", "awaiting ground truth")

    labels, before, after = [], [], []
    if ocr.get("cer_raw_mean") is not None:
        labels.append("CER")
        before.append(ocr["cer_raw_mean"])
        after.append(ocr.get("cer_corrected_mean"))
    if ocr.get("wer_raw_mean") is not None:
        labels.append("WER")
        before.append(ocr["wer_raw_mean"])
        after.append(ocr.get("wer_corrected_mean"))

    x = np.arange(len(labels))
    width = 0.36
    ax.bar(x - width / 2, before, width, label="raw OCR", color=PALETTE["muted"])
    if all(a is not None for a in after):
        colours = [PALETTE["good"] if a < b else PALETTE["bad"] for a, b in zip(after, before)]
        ax.bar(x + width / 2, after, width, label="after correction", color=colours)
        for i, (b, a) in enumerate(zip(before, after)):
            delta = (a - b) / b * 100 if b else 0.0
            ax.annotate(f"{delta:+.1f}%", (i + width / 2, a), textcoords="offset points",
                        xytext=(0, 4), ha="center", fontsize=8)
    else:
        ax.text(0.98, 0.95, "corrector not trained yet", ha="right", va="top",
                fontsize=8, color=PALETTE["bad"], transform=ax.transAxes)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("error rate")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=8)
    ax.set_title(f"OCR error on {ocr.get('n_pages', 0)} hand-transcribed pages")
    fig.tight_layout()
    return _finish(fig, out / "cer_before_after.png",
                   "hand-transcribed ground truth, not synthetic")


def fig_latency_breakdown(ablations: list[dict], out: Path) -> Path | None:
    """Median and p95 latency per stage, per arm."""
    rows = [r for r in ablations if r.get("status") == "ok"]
    if not rows:
        log.warning("no completed arms; skipping latency figure")
        return None

    stages = [("retrieve_ms", "retrieve"), ("generate_ms", "generate"), ("verify_ms", "verify")]
    names = [r["arm"] for r in rows]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)

    bottoms = np.zeros(len(rows))
    colours = [PALETTE["primary"], PALETTE["secondary"], PALETTE["good"]]
    for (key, label), colour in zip(stages, colours):
        values = np.array([_f(r, f"{key}_median") or 0.0 for r in rows])
        ax.barh(names, values, left=bottoms, label=label, color=colour)
        bottoms += values
    ax.set_xlabel("median latency (ms)")
    ax.invert_yaxis()
    ax.grid(alpha=0.25, axis="x")
    ax.set_title("Median latency by stage")
    ax.legend(fontsize=8)
    ax.tick_params(labelsize=8)

    p95 = [_f(r, "total_ms_p95") or 0.0 for r in rows]
    med = [_f(r, "total_ms_median") or 0.0 for r in rows]
    ax2.barh(names, p95, color=PALETTE["muted"], label="p95 total")
    ax2.barh(names, med, height=0.5, color=PALETTE["primary"], label="median total")
    ax2.set_xlabel("latency (ms)")
    ax2.grid(alpha=0.25, axis="x")
    ax2.set_title("Total latency: median and p95")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    return _finish(fig, out / "latency_breakdown.png", "per-stage timings")


def fig_abstention(ablations: list[dict], out: Path) -> Path | None:
    """True against false abstention rates for the generation arms."""
    rows = [r for r in ablations
            if r.get("status") == "ok" and _f(r, "true_abstention_rate") is not None]
    if not rows:
        log.warning("no arms with abstention data; skipping figure")
        return None

    names = [r["arm"] for r in rows]
    true_rate = [_f(r, "true_abstention_rate") or 0.0 for r in rows]
    false_rate = [_f(r, "false_abstention_rate") or 0.0 for r in rows]

    x = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(x - width / 2, true_rate, width, label="true abstention (unanswerable)",
           color=PALETTE["good"])
    ax.bar(x + width / 2, false_rate, width, label="false abstention (answerable)",
           color=PALETTE["bad"])
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("rate")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.25, axis="y")
    n_un = rows[0].get("n_unanswerable", "?")
    n_an = rows[0].get("n_answerable", "?")
    ax.set_title(f"Abstention behaviour (n={n_un} unanswerable, {n_an} answerable)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _finish(fig, out / "abstention_rates.png",
                   "higher green and lower red is better")


def fig_answer_quality(ablations: list[dict], out: Path) -> Path | None:
    """Answer quality per generation arm, with bootstrap intervals."""
    rows = [r for r in ablations
            if r.get("status") == "ok" and _f(r, "numeric_match_mean") is not None]
    if not rows:
        log.warning("no generation arms with answer scores; skipping figure")
        return None

    metrics = [("numeric_match", "numeric match"),
               ("citation_precision", "citation precision"),
               ("faithful", "judged faithful")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(13, 4.2), sharey=True)
    names = [r["arm"] for r in rows]

    for ax, (key, label) in zip(np.atleast_1d(axes), metrics):
        means = [_f(r, f"{key}_mean") for r in rows]
        lows = [_f(r, f"{key}_ci_low") for r in rows]
        highs = [_f(r, f"{key}_ci_high") for r in rows]
        ys = np.arange(len(names))
        vals = [m or 0.0 for m in means]
        errs = [[(m or 0) - (lo if lo is not None else (m or 0)) for m, lo in zip(means, lows)],
                [(hi if hi is not None else (m or 0)) - (m or 0) for m, hi in zip(means, highs)]]
        ax.barh(ys, vals, color=PALETTE["primary"], xerr=np.abs(errs),
                error_kw={"ecolor": PALETTE["muted"], "capsize": 3, "lw": 1})
        ax.set_yticks(ys)
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlim(0, 1.05)
        ax.invert_yaxis()
        ax.grid(alpha=0.25, axis="x")
        ax.set_title(label, fontsize=10)
        n = rows[0].get(f"{key}_n", "?")
        ax.set_xlabel(f"mean (n={n})", fontsize=8)

    fig.suptitle("Answer quality with 95% bootstrap intervals — "
                 "overlapping intervals mean the arms are not separable", fontsize=10)
    fig.tight_layout()
    return _finish(fig, out / "answer_quality.png", "bootstrap CIs over a small gold set")


def fig_routing(cfg: Config, out: Path) -> Path | None:
    """Corpus composition: how pages were routed and at what confidence."""
    manifest = cfg.path("paths.manifest")
    rows = _read_csv(manifest)
    if not rows:
        log.warning("no manifest; skipping routing figure")
        return None

    total = sum(int(r["page_count"]) for r in rows)
    ocr = sum(int(r["ocr_page_count"]) for r in rows)
    confs = [c for r in rows if (c := _f(r, "mean_ocr_conf")) is not None and c > 0]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax.pie([ocr, total - ocr], labels=[f"OCR\n{ocr} pages", f"text layer\n{total - ocr} pages"],
           colors=[PALETTE["secondary"], PALETTE["primary"]], autopct="%1.1f%%",
           textprops={"fontsize": 9})
    ax.set_title(f"Per-page routing across {len(rows)} documents ({total} pages)")

    if confs:
        ax2.hist(confs, bins=16, color=PALETTE["primary"], edgecolor="white")
        ax2.set_xlabel("document mean OCR confidence (%)")
        ax2.set_ylabel("documents")
        ax2.grid(alpha=0.25, axis="y")
        ax2.set_title("OCR confidence distribution")
    fig.tight_layout()
    return _finish(fig, out / "corpus_routing.png", "measured, not asserted")


def build_all(cfg: Config) -> list[Path]:
    """Generate every figure the data supports. Returns the paths written."""
    import json

    results = cfg.path("paths.results")
    out = results / "figures"
    out.mkdir(parents=True, exist_ok=True)

    per_item = _read_csv(results / "metrics.csv")
    ablations = _read_csv(results / "ablations.csv")
    ocr_path = results / "ocr_metrics.json"
    ocr = json.loads(ocr_path.read_text()) if ocr_path.exists() else {"status": "NOT_AVAILABLE"}

    made: list[Path] = []
    for fn, args in (
        (fig_retrieval_curves, (ablations, out)),
        (fig_confidence_vs_accuracy, (per_item, out)),
        (fig_cer_before_after, (ocr, out)),
        (fig_latency_breakdown, (ablations, out)),
        (fig_abstention, (ablations, out)),
        (fig_answer_quality, (ablations, out)),
        (fig_routing, (cfg, out)),
    ):
        try:
            path = fn(*args)
            if path:
                made.append(path)
        except Exception as exc:  # noqa: BLE001 - one bad figure must not block the rest
            log.error("figure failed", extra={"figure": fn.__name__, "error": str(exc)})
    return made


if __name__ == "__main__":
    import sys
    from pathlib import Path as _P
    sys.path.insert(0, str(_P(__file__).resolve().parent.parent))
    from core.logging_utils import setup_logging

    setup_logging(level="INFO", as_json=False)
    paths = build_all(Config.load())
    print(f"wrote {len(paths)} figures")
    for p in paths:
        print(f"  {p}")
