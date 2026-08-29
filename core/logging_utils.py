"""Structured logging and per-stage timing.

Timings collected here feed the latency table in the evaluation harness, so the
stage names used by :func:`timed` and :class:`StageTimer` are the same strings
that appear in ``results/metrics.csv``.
"""

from __future__ import annotations

import functools
import json
import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

# Collected in-process; the eval harness drains this between questions.
_TIMINGS: dict[str, list[float]] = {}

_RESERVED = frozenset(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """Renders log records as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        """Render one log record."""
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class HumanFormatter(logging.Formatter):
    """Compact single-line format for interactive runs."""

    def format(self, record: logging.LogRecord) -> str:
        """Render one log record."""
        extras = {
            k: v for k, v in record.__dict__.items()
            if k not in _RESERVED and not k.startswith("_")
        }
        suffix = "  " + " ".join(f"{k}={v}" for k, v in extras.items()) if extras else ""
        return f"{record.levelname:<7} {record.name:<18} {record.getMessage()}{suffix}"


def setup_logging(level: str = "INFO", as_json: bool = True, log_file: str | Path | None = None) -> None:
    """Configure the root logger. Safe to call more than once."""
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    for handler in list(root.handlers):
        root.removeHandler(handler)

    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(JsonFormatter() if as_json else HumanFormatter())
    root.addHandler(stream)

    if log_file:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path)
        file_handler.setFormatter(JsonFormatter())
        root.addHandler(file_handler)


class StructuredAdapter(logging.LoggerAdapter):
    """A LoggerAdapter that merges per-call ``extra`` instead of discarding it.

    ``logging.LoggerAdapter.process`` overwrites ``kwargs["extra"]`` with the
    adapter's own mapping, which silently drops every field passed at the call
    site. Since the structured fields emitted here are what the results tables
    are built from, that default would quietly hollow out the whole log.
    """

    def process(self, msg: str, kwargs: Any) -> tuple[str, Any]:
        """Merge structured fields into the log record."""
        merged = {**(self.extra or {}), **(kwargs.get("extra") or {})}
        kwargs["extra"] = merged
        return msg, kwargs


def get_logger(name: str) -> StructuredAdapter:
    """Return a logger that accepts structured fields via ``extra=``."""
    return StructuredAdapter(logging.getLogger(name), {})


@contextmanager
def StageTimer(stage: str, logger: logging.Logger | logging.LoggerAdapter | None = None, **fields: Any) -> Iterator[dict[str, float]]:
    """Time a block of work and record it under ``stage``.

    Yields a dict that gains an ``elapsed_ms`` key on exit, so callers can copy
    the measurement into a :class:`~core.schemas.PageRecord`.
    """
    result: dict[str, float] = {}
    start = time.perf_counter()
    try:
        yield result
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        result["elapsed_ms"] = elapsed_ms
        _TIMINGS.setdefault(stage, []).append(elapsed_ms)
        if logger is not None:
            logger.debug("stage complete", extra={"stage": stage, "elapsed_ms": round(elapsed_ms, 2), **fields})


def timed(stage: str) -> Callable[[F], F]:
    """Decorator recording a function's wall-clock time under ``stage``."""

    def decorator(func: F) -> F:
        """Wrap the function so its runtime is recorded."""

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            """Time the call and record it."""
            with StageTimer(stage):
                return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator


def get_timings() -> dict[str, list[float]]:
    """Return a copy of all timings recorded so far, keyed by stage."""
    return {stage: list(values) for stage, values in _TIMINGS.items()}


def reset_timings() -> None:
    """Clear recorded timings. The eval harness calls this between questions."""
    _TIMINGS.clear()


def summarize_timings() -> dict[str, dict[str, float]]:
    """Median, p95, and count per stage, for the latency table."""
    import numpy as np

    summary: dict[str, dict[str, float]] = {}
    for stage, values in _TIMINGS.items():
        if not values:
            continue
        arr = np.asarray(values, dtype=float)
        summary[stage] = {
            "median_ms": float(np.median(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "mean_ms": float(arr.mean()),
            "count": int(arr.size),
        }
    return summary
