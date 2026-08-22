"""Configuration loading, ablation overlays, and reproducibility stamps.

All tunables live in ``configs/default.yaml``. An ablation config states only
its diff from the default and is deep-merged on top. Every results file carries
:func:`Config.provenance`, which pins the exact config content and git commit
that produced it.

Access is by dot-path (``cfg["retrieve.rerank.enabled"]``) rather than through
mirrored dataclasses, because ablation overlays routinely introduce keys that a
fixed dataclass hierarchy would reject. :meth:`Config.require` raises on a
missing key, so typos fail loudly at startup instead of silently defaulting.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Iterator, Mapping

import yaml

_MISSING = object()

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


def deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overlay`` onto ``base``, returning a new dict.

    Nested mappings are merged key by key; every other type (including lists)
    is replaced wholesale by the overlay value.
    """
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def git_commit(short: bool = False) -> str:
    """Return the current git commit hash, or ``"unknown"`` outside a repo.

    Appends ``"-dirty"`` when the working tree has uncommitted changes, so a
    results file can never silently claim to come from a clean commit.
    """
    try:
        args = ["git", "rev-parse"] + (["--short"] if short else []) + ["HEAD"]
        commit = subprocess.check_output(
            args, cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
        return f"{commit}-dirty" if dirty else commit
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


class Config:
    """An immutable, dot-path-addressable configuration tree."""

    def __init__(self, data: Mapping[str, Any], sources: list[str] | None = None) -> None:
        self._data: dict[str, Any] = copy.deepcopy(dict(data))
        self._sources: list[str] = list(sources or [])

    # -- construction ------------------------------------------------------

    @classmethod
    def load(
        cls,
        path: str | Path | None = None,
        overlays: list[str | Path] | None = None,
        overrides: Mapping[str, Any] | None = None,
    ) -> "Config":
        """Load the default config, then apply overlay files and dot-path overrides.

        Args:
            path: Base config file. Defaults to ``configs/default.yaml``.
            overlays: Ablation config files, applied in order.
            overrides: Dot-path values applied last, e.g. from a CLI flag.

        Raises:
            FileNotFoundError: if any named config file is missing.
        """
        base_path = Path(path) if path else DEFAULT_CONFIG_PATH
        if not base_path.exists():
            raise FileNotFoundError(f"config file not found: {base_path}")
        data = yaml.safe_load(base_path.read_text()) or {}
        sources = [str(base_path)]

        for overlay_path in overlays or []:
            op = Path(overlay_path)
            if not op.is_absolute():
                candidate = REPO_ROOT / op
                op = candidate if candidate.exists() else op
            if not op.exists():
                raise FileNotFoundError(f"overlay config not found: {overlay_path}")
            data = deep_merge(data, yaml.safe_load(op.read_text()) or {})
            sources.append(str(op))

        cfg = cls(data, sources)
        for dotted, value in (overrides or {}).items():
            cfg = cfg.with_override(dotted, value)
        return cfg

    def with_override(self, dotted: str, value: Any) -> "Config":
        """Return a copy with a single dot-path key replaced."""
        parts = dotted.split(".")
        patch: dict[str, Any] = {}
        cursor = patch
        for part in parts[:-1]:
            cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = value
        return Config(deep_merge(self._data, patch), self._sources + [f"override:{dotted}={value!r}"])

    def with_overlay(self, overlay: Mapping[str, Any], label: str = "inline") -> "Config":
        """Return a copy with ``overlay`` deep-merged on top. Used by the ablation runner."""
        return Config(deep_merge(self._data, overlay), self._sources + [f"overlay:{label}"])

    # -- access ------------------------------------------------------------

    def get(self, dotted: str, default: Any = _MISSING) -> Any:
        """Look up a dot-path key, returning ``default`` if absent.

        Raises:
            KeyError: if the key is absent and no default was supplied.
        """
        cursor: Any = self._data
        for part in dotted.split("."):
            if not isinstance(cursor, Mapping) or part not in cursor:
                if default is _MISSING:
                    raise KeyError(f"missing config key: {dotted!r} (looked in {self._sources})")
                return default
            cursor = cursor[part]
        return cursor

    def require(self, dotted: str) -> Any:
        """Look up a dot-path key that must exist.

        Raises:
            KeyError: if the key is absent.
        """
        return self.get(dotted)

    def section(self, dotted: str) -> "Config":
        """Return a sub-tree as its own :class:`Config`."""
        value = self.get(dotted)
        if not isinstance(value, Mapping):
            raise TypeError(f"config key {dotted!r} is not a section (got {type(value).__name__})")
        return Config(value, self._sources + [f"section:{dotted}"])

    def __getitem__(self, dotted: str) -> Any:
        return self.get(dotted)

    def __contains__(self, dotted: str) -> bool:
        return self.get(dotted, None) is not None

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def as_dict(self) -> dict[str, Any]:
        """Return a deep copy of the whole tree."""
        return copy.deepcopy(self._data)

    # -- paths -------------------------------------------------------------

    def path(self, dotted: str) -> Path:
        """Resolve a configured path, relative to the repo root, as an absolute :class:`Path`."""
        raw = Path(str(self.require(dotted)))
        return raw if raw.is_absolute() else (REPO_ROOT / raw)

    # -- reproducibility ---------------------------------------------------

    @property
    def config_hash(self) -> str:
        """A stable 12-character hash of the resolved configuration."""
        canonical = json.dumps(self._data, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]

    def subtree_hash(self, *dotted: str) -> str:
        """Hash only the named sub-trees.

        Used as a cache key so that, for example, changing a retrieval setting
        does not invalidate cached OCR output.
        """
        payload = {d: self.get(d, None) for d in dotted}
        canonical = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]

    def provenance(self) -> dict[str, Any]:
        """Reproducibility stamp written into every results file."""
        return {
            "config_hash": self.config_hash,
            "git_commit": git_commit(),
            "config_sources": ";".join(self._sources),
            "seed": self.get("seed", None),
        }

    def __repr__(self) -> str:
        return f"Config(hash={self.config_hash}, sources={self._sources})"


def set_global_seeds(seed: int) -> None:
    """Seed Python, NumPy, and Torch (if importable) for reproducible runs."""
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
