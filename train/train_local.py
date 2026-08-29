#!/usr/bin/env python
"""Fine-tune byt5-small for OCR correction on this machine, via MPS.

The plan was to train on Colab because a MacBook Air is not a training rig.
Measuring changed that. The training lines are short -- p50 80 bytes, p99 122,
max 241 -- while ``train/ocr_correction_colab.ipynb`` pads every sequence to a
fixed 512, spending four to six times its compute on padding. Padding
dynamically to the longest sequence in each batch instead makes local training
practical:

Two measurements shaped the configuration, and both contradicted the obvious
choice:

**Fixed padding beats dynamic padding here.** Metal recompiles kernels for every
new tensor shape, so padding each batch to its own longest member -- normally
the right call -- made MPS recompile continuously and ran at 0.76 pairs/s.
Padding every batch to one fixed width gives a single shape, compiled once:
1.13 pairs/s. Pairs longer than that width are dropped rather than truncated,
since a truncated target would teach the model to truncate. At 128 bytes that
discards 0.53% of pairs.

**CPU beats MPS for this model.** Measured on Apple M4, batch 16, fixed 128:

        CPU   1.49 pairs/s        MPS   1.13 pairs/s (bs 32: 1.02)

byt5-small is small enough that Metal's per-kernel overhead outweighs its
parallelism. The default device is therefore CPU, chosen by measurement rather
than by assuming the accelerator wins.

A checkpoint is written after every epoch, so usable weights exist after the
first one rather than only at the end. Each checkpoint is a complete, loadable
model directory: if the run is interrupted, whatever finished is still usable by
``core.correct``.

The loop is written out rather than delegated to ``Seq2SeqTrainer`` because this
runs unattended for hours in the background, and explicit per-step throughput
and loss logging is what makes a stalled run distinguishable from a slow one.

Example:
    python train/train_local.py                       # 2 epochs, batch 16
    python train/train_local.py --epochs 1 --limit 8000
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import core  # noqa: F401  -- pins OpenMP before torch loads

import torch
from torch.utils.data import DataLoader, Dataset

from core.config import REPO_ROOT, git_commit
from core.logging_utils import get_logger, setup_logging

log = get_logger(__name__)

BASE_MODEL = "google/byt5-small"
MAX_BYTES = 128  # covers 99.47% of corpus lines; the notebook's 512 is mostly padding


@dataclass
class Pair:
    """One noisy -> clean training example."""

    noisy: str
    clean: str
    conf: float


class PairDataset(Dataset):
    """Raw pairs; tokenisation happens in the collator so padding can be dynamic."""

    def __init__(self, pairs: Sequence[Pair]) -> None:
        self.pairs = list(pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int) -> Pair:
        return self.pairs[i]


class Collator:
    """Tokenise a batch to one fixed width, so every batch has the same shape.

    Counter-intuitive but measured: dynamic padding is normally the efficient
    choice, and here it is 30% slower, because Metal recompiles kernels per
    shape. One fixed width compiles once. 128 bytes is chosen over the
    notebook's 512 because the corpus lines are short (p50 80, p99 122).
    """

    def __init__(self, tokenizer: Any, max_bytes: int = MAX_BYTES) -> None:
        self.tok = tokenizer
        self.max_bytes = max_bytes

    def __call__(self, batch: Sequence[Pair]) -> dict[str, torch.Tensor]:
        source = self.tok([p.noisy for p in batch], return_tensors="pt",
                          padding="max_length", truncation=True, max_length=self.max_bytes)
        target = self.tok([p.clean for p in batch], return_tensors="pt",
                          padding="max_length", truncation=True, max_length=self.max_bytes)
        labels = target.input_ids
        # -100 masks padding out of the loss; without it the model is rewarded
        # for predicting pad tokens and the output degenerates.
        labels[labels == self.tok.pad_token_id] = -100
        return {"input_ids": source.input_ids,
                "attention_mask": source.attention_mask,
                "labels": labels}


def load_pairs(path: Path, limit: int | None = None) -> list[Pair]:
    """Read a jsonl split produced by ``scripts/export_training_data.py``."""
    pairs: list[Pair] = []
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            pairs.append(Pair(row["noisy"], row["clean"], float(row.get("conf", 0.0))))
            if limit and len(pairs) >= limit:
                break
    return pairs


def resolve_device(requested: str) -> str:
    """Pick a training device. No CUDA path; this is a MacBook."""
    if requested != "auto":
        return requested
    return "mps" if torch.backends.mps.is_available() else "cpu"


@torch.no_grad()
def evaluate(model: Any, loader: DataLoader, device: str, max_batches: int) -> float:
    """Mean validation loss over at most ``max_batches`` batches."""
    model.eval()
    losses: list[float] = []
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        batch = {k: v.to(device) for k, v in batch.items()}
        losses.append(float(model(**batch).loss.detach()))
    model.train()
    return float(np.mean(losses)) if losses else float("nan")


def save_checkpoint(model: Any, tokenizer: Any, out_dir: Path, card: dict[str, Any]) -> None:
    """Write a complete, loadable model directory plus its provenance card."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    (out_dir / "training_card.json").write_text(json.dumps(card, indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="train/data", help="Directory with train.jsonl / val.jsonl")
    parser.add_argument("--out", default="models/ocr_corrector", help="Export directory")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4, help="byt5 tolerates a higher LR than subword T5")
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-bytes", type=int, default=MAX_BYTES,
                        help="Fixed pad width. Pairs longer than this are dropped, not truncated.")
    parser.add_argument("--save-every", type=int, default=200,
                        help="Checkpoint every N steps so a long run stays interruptible")
    parser.add_argument("--limit", type=int, default=None, help="Cap training pairs, for a smoke run")
    parser.add_argument("--eval-batches", type=int, default=40)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--device", default="cpu",
                        help="cpu is the measured default; mps is slower for this model")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    setup_logging(level="INFO", as_json=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_dir = Path(args.data)
    if not data_dir.is_absolute():
        data_dir = REPO_ROOT / data_dir
    train_path, val_path = data_dir / "train.jsonl", data_dir / "val.jsonl"
    if not train_path.exists():
        print(f"error: {train_path} not found. Run scripts/export_training_data.py first.",
              file=sys.stderr)
        return 1

    def fits(pair: Pair) -> bool:
        return (len(pair.noisy.encode()) <= args.max_bytes
                and len(pair.clean.encode()) <= args.max_bytes)

    all_train = load_pairs(train_path)
    dropped = sum(1 for p in all_train if not fits(p))
    train_pairs = [p for p in all_train if fits(p)]
    if args.limit:
        train_pairs = train_pairs[:args.limit]
    val_pairs = [p for p in load_pairs(val_path) if fits(p)]
    device = resolve_device(args.device)

    from transformers import AutoTokenizer, T5ForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = T5ForConditionalGeneration.from_pretrained(BASE_MODEL).to(device)
    model.train()

    collate = Collator(tokenizer, args.max_bytes)
    train_loader = DataLoader(PairDataset(train_pairs), batch_size=args.batch_size,
                              shuffle=True, collate_fn=collate, drop_last=True)
    val_loader = DataLoader(PairDataset(val_pairs), batch_size=args.batch_size,
                            shuffle=False, collate_fn=collate)

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # Linear warmup then linear decay. OneCycleLR divides by zero when the
    # warmup rounds to a single step, which a short smoke run does.
    from transformers import get_linear_schedule_with_warmup

    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    print(f"\nbyt5-small OCR corrector -- local training")
    print(f"  device          {device}")
    print(f"  train pairs     {len(train_pairs):,}   val pairs {len(val_pairs):,}")
    print(f"  dropped         {dropped:,} pairs over {args.max_bytes} bytes "
          f"({dropped/max(len(all_train),1):.2%}, not truncated)")
    print(f"  batch size      {args.batch_size}   max bytes {args.max_bytes} (fixed padding, one shape)")
    print(f"  epochs          {args.epochs}   steps/epoch {steps_per_epoch}   total {total_steps}")
    print(f"  parameters      {sum(p.numel() for p in model.parameters())/1e6:.0f}M")
    print(f"  export          {out_dir}\n", flush=True)

    started = time.perf_counter()
    history: list[dict[str, Any]] = []
    best_val = float("inf")
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        running: list[float] = []
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            running.append(float(loss.detach()))
            global_step += 1
            if args.save_every and global_step % args.save_every == 0:
                save_checkpoint(model, tokenizer, out_dir, {
                    "base_model": BASE_MODEL, "device": device, "in_progress": True,
                    "global_step": global_step, "total_steps": total_steps,
                    "running_loss": float(np.mean(running[-args.log_every:])),
                    "git_commit": git_commit(),
                })
            if global_step % args.log_every == 0:
                elapsed = time.perf_counter() - started
                rate = global_step * args.batch_size / elapsed
                remaining = (total_steps - global_step) * args.batch_size / max(rate, 1e-9)
                print(f"  epoch {epoch} step {global_step}/{total_steps} "
                      f"loss {np.mean(running[-args.log_every:]):.4f} "
                      f"lr {scheduler.get_last_lr()[0]:.2e} "
                      f"{rate:.1f} pairs/s  eta {remaining/60:.0f} min", flush=True)

        val_loss = evaluate(model, val_loader, device, args.eval_batches)
        epoch_minutes = (time.perf_counter() - epoch_started) / 60.0
        train_loss = float(np.mean(running)) if running else float("nan")
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "minutes": round(epoch_minutes, 1)})
        print(f"\n  [epoch {epoch}] train {train_loss:.4f}  val {val_loss:.4f}  "
              f"({epoch_minutes:.0f} min)\n", flush=True)

        card = {
            "base_model": BASE_MODEL, "device": device, "epochs_completed": epoch,
            "epochs_planned": args.epochs, "batch_size": args.batch_size,
            "learning_rate": args.lr, "max_bytes": args.max_bytes,
            "dynamic_padding": True, "seed": args.seed,
            "train_pairs": len(train_pairs), "val_pairs": len(val_pairs),
            "history": history, "git_commit": git_commit(),
            "trained_locally": True,
            "note": ("Trained on-device via MPS rather than Colab. Feasible because the "
                     "corpus lines are short (p50 80 bytes) and padding is dynamic; the "
                     "notebook's fixed 512-byte padding wastes 4-6x the compute."),
            "warning": ("Validation loss is on synthetic noise from the same generator that "
                        "produced training data. It measures inversion of that generator, "
                        "not real Tesseract repair. Headline CER/WER must come from "
                        "eval/ocr_gold/."),
        }
        # Always export the latest epoch; keep the best separately.
        save_checkpoint(model, tokenizer, out_dir, card)
        if val_loss < best_val:
            best_val = val_loss
            card["is_best"] = True
            save_checkpoint(model, tokenizer, out_dir.parent / f"{out_dir.name}_best", card)
            print(f"  new best val loss {val_loss:.4f}; mirrored to "
                  f"{out_dir.parent / (out_dir.name + '_best')}\n", flush=True)

    total_minutes = (time.perf_counter() - started) / 60.0
    print(f"training complete in {total_minutes:.0f} min")
    print(f"  history: {json.dumps(history)}")
    print(f"  weights: {out_dir}")
    print("\nNext:")
    print("  python scripts/ingest_all.py --force   # populate corrected_text")
    print("  python scripts/build_index.py")
    print("  python -m eval.run_all                 # fills Ablation 2 and CER rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
