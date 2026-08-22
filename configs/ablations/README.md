# Ablation overlays

Each file states only its *diff* from `configs/default.yaml`, which is
deep-merged underneath it. Run one with:

```bash
python scripts/ingest_all.py --overlay configs/ablations/<name>.yaml
```

The ablation runner (`python -m eval.run_all`, Phase 5) applies these
automatically and records the resulting config hash in every results row.

Ablation 1 (preprocessing) is exercised at ingestion time:

| Overlay | Isolates |
| --- | --- |
| `no_preprocess.yaml` | the whole preprocessing stage |
| `no_deskew.yaml` / `deskew_only.yaml` | page straightening |
| `no_denoise.yaml`, `no_threshold.yaml` | denoising, binarisation |
| `deskew_hough.yaml`, `deskew_min_area_rect.yaml` | the skew estimator |

Ablations 3 and 4 are exercised at query time and need no re-ingestion, only a
rebuilt index when chunking changes:

| Overlay | Isolates |
| --- | --- |
| `retrieval_dense_only.yaml` | the bi-encoder alone |
| `retrieval_bm25_only.yaml` | the lexical channel alone |
| `retrieval_hybrid_no_rerank.yaml` | the gain from RRF fusion |
| `retrieval_hybrid_rerank.yaml` | the full stack (named baseline) |
| `no_confidence_gate.yaml` | the OCR confidence gate |

Ablations 2, 5 and 6 (OCR correction, verification/abstention, and LLM backend)
touch stages built in later phases; their overlays are added with those phases.
