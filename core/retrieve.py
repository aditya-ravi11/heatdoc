"""Stage 7: hybrid retrieval.

The pipeline is BM25 and dense retrieval in parallel, fused with reciprocal
rank fusion, optionally reranked by a cross-encoder, then passed through an OCR
confidence gate. Every stage is switchable from config because the whole thing
is Ablations 3 and 4: ``dense`` vs ``bm25`` vs ``hybrid`` vs ``hybrid+rerank``,
and confidence gating on vs off.

Why RRF rather than a weighted score blend: BM25 scores are unbounded and
corpus-dependent while cosine similarities sit in ``[-1, 1]``, so any fixed
blend weight is really a hidden hyperparameter tuned to one corpus. RRF uses
only rank position, so it needs no calibration and cannot be quietly wrong when
the corpus grows.

The confidence gate exists because this corpus is 41% OCR. A chunk read at 45%
mean confidence may contain a hallucinated digit, and a wrong number in a heat
advisory is worse than no number. The gate down-weights rather than drops, so a
low-confidence chunk carrying an overwhelming lexical match can still surface —
it just has to earn it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

from core.chunk import Chunk
from core.config import Config
from core.index import LoadedIndex, embed_query, load_index, tokenize
from core.logging_utils import StageTimer, get_logger

log = get_logger(__name__)


@dataclass
class Retrieved:
    """One retrieved chunk with the score trail that produced it.

    Keeping every intermediate score is what makes the ablation table
    explicable: when reranking changes an answer, the paper needs to say which
    stage moved the chunk and by how much.

    Attributes:
        row_id: Position in the index; the join key across all three artifacts.
        score: Final score after every enabled stage.
        dense_rank: 1-based rank from dense retrieval, ``None`` if it did not
            appear or dense retrieval was disabled.
        bm25_rank: 1-based rank from BM25, same convention.
        rrf_score: Score after fusion, before reranking and gating.
        rerank_score: Raw cross-encoder logit, ``None`` when reranking is off.
        conf_penalised: True when the confidence gate reduced this score.
        dense_similarity: Cosine similarity between the query and this chunk's
            own stored vector. Diagnostic only.
        corpus_similarity: Best cosine similarity between the query and ANY
            passage in the corpus. Identical on every result of a given query
            and identical across retrieval modes, which is what makes it usable
            as the abstention gate. See :func:`corpus_similarity`.
    """

    chunk: Chunk
    row_id: int
    score: float
    dense_similarity: float | None = None
    corpus_similarity: float | None = None
    dense_rank: int | None = None
    bm25_rank: int | None = None
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    conf_penalised: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-safe dict."""
        return {
            "chunk_id": self.chunk.chunk_id, "doc_id": self.chunk.doc_id,
            "page_number": self.chunk.page_number, "row_id": self.row_id,
            "score": self.score, "dense_rank": self.dense_rank, "bm25_rank": self.bm25_rank,
            "dense_score": self.dense_score, "bm25_score": self.bm25_score,
            "rrf_score": self.rrf_score, "rerank_score": self.rerank_score,
            "dense_similarity": self.dense_similarity,
            "corpus_similarity": self.corpus_similarity,
            "mean_conf": self.chunk.mean_conf, "min_conf": self.chunk.min_conf,
            "route": self.chunk.route.value, "conf_penalised": self.conf_penalised,
            "bbox": self.chunk.bbox.to_dict(), "heading": self.chunk.heading,
        }


def dense_search(query: str, index: LoadedIndex, cfg: Config, k: int,
                 embedder: Any | None = None) -> list[tuple[int, float]]:
    """Return ``(row_id, similarity)`` pairs, best first."""
    vector = embed_query(query, cfg, embedder)
    k = min(k, len(index.chunks))
    scores, ids = index.faiss_index.search(vector, k)
    return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]


def bm25_search(query: str, index: LoadedIndex, k: int) -> list[tuple[int, float]]:
    """Return ``(row_id, bm25_score)`` pairs, best first."""
    scores = np.asarray(index.bm25.get_scores(tokenize(query)), dtype=np.float64)
    k = min(k, scores.size)
    if k <= 0:
        return []
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top])]
    return [(int(i), float(scores[i])) for i in top if scores[i] > 0.0]


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[tuple[int, float]]], rrf_k: int
) -> dict[int, float]:
    """Fuse ranked lists by ``sum(1 / (rrf_k + rank))``.

    Args:
        ranked_lists: Each a list of ``(row_id, score)`` ordered best first.
            Scores are ignored; only position contributes.
        rrf_k: Damping constant. Larger values flatten the contribution of top
            ranks, making fusion more democratic across retrievers.
    """
    fused: dict[int, float] = {}
    for ranked in ranked_lists:
        for position, (row_id, _score) in enumerate(ranked, start=1):
            fused[row_id] = fused.get(row_id, 0.0) + 1.0 / (rrf_k + position)
    return fused


_RERANKER_CACHE: dict[tuple[str, str], Any] = {}


def load_reranker(cfg: Config) -> Any:
    """Load and memoise the cross-encoder.

    Raises:
        RuntimeError: naming the model, if it cannot be loaded. Reranking is an
            explicit config choice, so failing to honour it must be loud.
    """
    from sentence_transformers import CrossEncoder

    model_name = str(cfg.require("retrieve.rerank.model"))
    device = str(cfg.get("retrieve.rerank.device", "cpu"))
    key = (model_name, device)
    if key not in _RERANKER_CACHE:
        try:
            _RERANKER_CACHE[key] = CrossEncoder(model_name, device=device)
        except Exception as exc:  # noqa: BLE001 - re-raised with remediation
            raise RuntimeError(
                f"could not load reranker {model_name!r} on {device!r}: {exc}\n"
                f"Either make the model available, or set retrieve.rerank.enabled: false"
            ) from exc
    return _RERANKER_CACHE[key]


def attach_dense_similarity(
    query: str, results: list[Retrieved], index: LoadedIndex, cfg: Config,
    embedder: Any | None = None,
) -> list[Retrieved]:
    """Attach a mode-independent cosine similarity to every result.

    The abstention gate needs to answer "does the corpus contain anything
    relevant to this question?", which is a property of the corpus and the
    question -- not of which retriever happened to run. ``Retrieved.score``
    cannot answer it, because its scale changes completely with configuration:
    on one measured query the same top-ranked chunk scored 8.13 after
    reranking, 0.031 as an RRF score, 18.03 under BM25, and 0.80 under dense
    retrieval alone. Any single absolute floor on ``score`` therefore means
    four different things across the Ablation 3 arms, and would have made the
    no-rerank arm abstain on questions it answers correctly -- confounding
    Ablation 3 with Ablation 5.

    Cosine similarity against the stored passage vector is bounded, comparable,
    and identical across all arms. The vectors are already in the FAISS index,
    so they are reconstructed rather than re-encoded: exact, and effectively
    free.
    """
    if not results:
        return results
    try:
        query_vector = embed_query(query, cfg, embedder)[0]
        for r in results:
            stored = index.faiss_index.reconstruct(int(r.row_id))
            r.dense_similarity = float(np.dot(query_vector, stored))
    except Exception as exc:  # noqa: BLE001 - gate degrades, retrieval still returns
        log.warning("could not attach dense similarity; abstention gate will be skipped",
                    extra={"error": str(exc)})
    return results


def corpus_similarity(query: str, index: LoadedIndex, cfg: Config,
                      embedder: Any | None = None) -> float | None:
    """Best cosine similarity between the query and any passage in the corpus.

    This is the abstention gate's signal. It deliberately ignores the configured
    retriever and searches the dense index directly, so the value is identical
    across every Ablation 3 arm. Taking the max over whatever the active
    retriever happened to return is not equivalent: in BM25-only mode the
    lexically-best chunks need not include the semantically-closest one, which
    made the same unanswerable question score 0.543 under BM25 and 0.565 under
    dense retrieval -- straddling the floor, so the arms disagreed about
    whether to abstain.

    Returns:
        The similarity, or ``None`` if the dense index could not be searched,
        in which case the caller skips the gate rather than guessing.
    """
    try:
        vector = embed_query(query, cfg, embedder)
        scores, ids = index.faiss_index.search(vector, 1)
        return float(scores[0][0]) if ids[0][0] >= 0 else None
    except Exception as exc:  # noqa: BLE001 - gate degrades, retrieval still returns
        log.warning("corpus similarity unavailable; abstention gate will be skipped",
                    extra={"error": str(exc)})
        return None


def apply_confidence_gate(results: list[Retrieved], cfg: Config) -> list[Retrieved]:
    """Down-weight chunks whose OCR confidence is below the configured floor.

    Multiplicative rather than subtractive so the penalty is scale-free: it
    behaves the same on RRF scores in the 0.01 range and cross-encoder logits in
    the tens.
    """
    if not bool(cfg.get("retrieve.confidence_gate.enabled", True)):
        return results
    floor = float(cfg.get("retrieve.confidence_gate.min_mean_conf", 65.0))
    penalty = float(cfg.get("retrieve.confidence_gate.penalty", 0.35))
    gated = 0
    for r in results:
        if r.chunk.mean_conf < floor:
            # Penalty is applied to magnitude so a negative cross-encoder logit
            # is pushed further down, not accidentally promoted.
            r.score = r.score * penalty if r.score >= 0 else r.score / max(penalty, 1e-6)
            r.conf_penalised = True
            gated += 1
    if gated:
        log.debug("confidence gate applied", extra={"gated": gated, "floor": floor})
    return results


def retrieve(
    query: str,
    cfg: Config,
    index: LoadedIndex | None = None,
    embedder: Any | None = None,
    top_k: int | None = None,
) -> list[Retrieved]:
    """Run the configured retrieval pipeline for one query.

    Args:
        index: A preloaded index. Pass one when running an evaluation sweep;
            reloading per query dominates the latency measurements otherwise.
        top_k: Overrides ``retrieve.top_k`` for this call.

    Returns:
        Up to ``top_k`` results, best first.

    Raises:
        ValueError: on an unknown ``retrieve.mode``.
    """
    index = index or load_index(cfg)
    mode = str(cfg.get("retrieve.mode", "hybrid"))
    k = int(top_k if top_k is not None else cfg.get("retrieve.top_k", 10))
    candidate_k = int(cfg.get("retrieve.candidate_k", 40))

    dense_hits: list[tuple[int, float]] = []
    bm25_hits: list[tuple[int, float]] = []

    with StageTimer("retrieve.search", log, mode=mode):
        if mode in ("dense", "hybrid"):
            dense_hits = dense_search(query, index, cfg, candidate_k, embedder)
        if mode in ("bm25", "hybrid"):
            bm25_hits = bm25_search(query, index, candidate_k)
        if mode not in ("dense", "bm25", "hybrid"):
            raise ValueError(f"unknown retrieve.mode: {mode!r} (expected dense, bm25, or hybrid)")

    dense_rank = {row: i for i, (row, _) in enumerate(dense_hits, start=1)}
    bm25_rank = {row: i for i, (row, _) in enumerate(bm25_hits, start=1)}
    dense_score = dict(dense_hits)
    bm25_score = dict(bm25_hits)

    if mode == "hybrid":
        fused = reciprocal_rank_fusion([dense_hits, bm25_hits], int(cfg.get("retrieve.rrf_k", 60)))
    elif mode == "dense":
        fused = {row: score for row, score in dense_hits}
    else:
        fused = {row: score for row, score in bm25_hits}

    results = [
        Retrieved(
            chunk=index.chunks[row_id], row_id=row_id, score=score,
            dense_rank=dense_rank.get(row_id), bm25_rank=bm25_rank.get(row_id),
            dense_score=dense_score.get(row_id), bm25_score=bm25_score.get(row_id),
            rrf_score=score if mode == "hybrid" else None,
        )
        for row_id, score in fused.items()
    ]
    results.sort(key=lambda r: r.score, reverse=True)

    if bool(cfg.get("retrieve.rerank.enabled", True)) and results:
        top_n = int(cfg.get("retrieve.rerank.top_n", 20))
        head, tail = results[:top_n], results[top_n:]
        with StageTimer("retrieve.rerank", log, candidates=len(head)):
            reranker = load_reranker(cfg)
            scores = reranker.predict([(query, r.chunk.text) for r in head],
                                      show_progress_bar=False)
        for r, s in zip(head, scores):
            r.rerank_score = float(s)
            r.score = float(s)
        head.sort(key=lambda r: r.score, reverse=True)
        # Reranked candidates always outrank the unreranked tail: the tail's
        # RRF scores are on a different scale and are not comparable.
        results = head + tail

    results = apply_confidence_gate(results, cfg)
    results.sort(key=lambda r: r.score, reverse=True)
    results = attach_dense_similarity(query, results[:k], index, cfg, embedder)
    gate_signal = corpus_similarity(query, index, cfg, embedder)
    for r in results:
        r.corpus_similarity = gate_signal

    log.info(
        "retrieved",
        extra={"mode": mode, "returned": min(k, len(results)), "candidates": len(results),
               "reranked": bool(cfg.get("retrieve.rerank.enabled", True)),
               "top_score": round(results[0].score, 4) if results else None},
    )
    return results
