# Ablation overlays

Each file states only its *diff* from `configs/default.yaml`, which is
deep-merged underneath it. Run one with:

```bash
python scripts/ingest_all.py --overlay configs/ablations/<name>.yaml
```

The ablation runner (`python -m eval.run_all`, Phase 5) applies these
automatically and records the resulting config hash in every results row.

Ablation 1 (preprocessing) is exercised at ingestion time and its overlays live
here now. Ablations 2-6 touch stages built in later phases; their overlays are
added with those phases.
