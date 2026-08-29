"""Stage 10: advisory mode, and the end-to-end ask pipeline.

:func:`ask` is the single path every caller uses -- the CLI, the API, and the
evaluation harness all go through it, so what the paper measures is exactly
what the application does.

:func:`draft_advisory` is what makes this an application rather than a search
box. Given a district and a forecast temperature, it retrieves the alert
thresholds that actually apply, then drafts a short public advisory grounded in
them. The same verification and abstention machinery applies, and that matters
more here than anywhere else: an advisory that invents an alert band, or reads
a threshold off a garbled scan, is actively harmful. Abstaining is the correct
output when the corpus has no threshold covering the forecast temperature.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.config import Config
from core.generate import AbstainReason, Answer, generate
from core.index import LoadedIndex, load_index
from core.llm import LLMBackend
from core.logging_utils import StageTimer, get_logger, reset_timings, summarize_timings
from core.retrieve import retrieve
from core.verify import verify

log = get_logger(__name__)


def ask(
    question: str,
    cfg: Config,
    index: LoadedIndex | None = None,
    backend: LLMBackend | None = None,
    top_k: int | None = None,
) -> Answer:
    """Retrieve, generate, and verify: the complete question-answering path.

    Args:
        index: Preloaded index. Pass one across an evaluation sweep so index
            load time does not dominate the per-question latency numbers.

    Returns:
        A verified :class:`Answer`, possibly an abstention.
    """
    index = index or load_index(cfg)

    with StageTimer("ask.retrieve", log) as t_retrieve:
        results = retrieve(question, cfg, index=index, top_k=top_k)

    answer = generate(question, results, cfg, backend=backend)
    answer = verify(answer, cfg)
    answer.timings_ms.setdefault("retrieve", t_retrieve["elapsed_ms"])
    answer.timings_ms["total"] = sum(
        v for k, v in answer.timings_ms.items() if k != "total"
    )
    log.info(
        "answered",
        extra={"abstained": answer.abstained,
               "abstain_reason": answer.abstain_reason.value if answer.abstain_reason else None,
               "claims": len(answer.claims), "citations": len(answer.citations),
               "total_ms": round(answer.timings_ms.get("total", 0.0), 1)},
    )
    return answer


def _advisory_query(district: str, forecast_temp_c: float) -> str:
    """Build the retrieval query for an advisory.

    Retrieval is driven by the vocabulary of threshold tables -- alert colours,
    temperature bands, health actions -- rather than by the district name
    alone, because most districts have no plan of their own and the applicable
    thresholds sit in a state or national document.
    """
    return (
        f"{district} heat action plan alert threshold temperature "
        f"yellow orange red alert {forecast_temp_c:g} degrees celsius "
        f"heat wave severe heat wave criteria health advisory actions"
    )


def draft_advisory(
    district: str,
    forecast_temp_c: float,
    cfg: Config,
    index: LoadedIndex | None = None,
    backend: LLMBackend | None = None,
) -> Answer:
    """Draft a public heat advisory grounded in retrieved plan thresholds.

    Args:
        district: District or city name, used to steer retrieval toward a
            local plan where one exists.
        forecast_temp_c: Forecast maximum temperature in degrees Celsius.

    Returns:
        A verified :class:`Answer` whose ``answer`` is the advisory text, or an
        abstention when no threshold in the corpus covers the forecast.
    """
    index = index or load_index(cfg)
    top_k = int(cfg.get("advisory.retrieve_top_k", 8))

    with StageTimer("advisory.retrieve", log, district=district) as t_retrieve:
        results = retrieve(_advisory_query(district, forecast_temp_c), cfg,
                           index=index, top_k=top_k)

    answer = generate(
        question=f"What heat advisory should {district} issue for a forecast of "
                 f"{forecast_temp_c:g} degrees Celsius?",
        results=results, cfg=cfg, backend=backend,
        prompt_key="advisory.prompt_file",
        prompt_vars={
            "district": district,
            "forecast_temp_c": f"{forecast_temp_c:g}",
            "max_words": int(cfg.get("advisory.max_words", 220)),
        },
    )
    answer = verify(answer, cfg)
    answer.timings_ms.setdefault("retrieve", t_retrieve["elapsed_ms"])
    answer.timings_ms["total"] = sum(v for k, v in answer.timings_ms.items() if k != "total")
    log.info(
        "advisory drafted",
        extra={"district": district, "forecast_temp_c": forecast_temp_c,
               "abstained": answer.abstained, "citations": len(answer.citations)},
    )
    return answer
