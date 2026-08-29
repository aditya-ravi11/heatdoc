"""LLM backends behind one interface.

Two implementations: ``ollama`` (local, the default) and ``groq`` (hosted,
optional). Switching between them is a one-line change in ``configs/*.yaml`` --
``llm.backend`` -- and nothing above this module knows which one is in use.

Neither backend ever falls back to the other. If the local model is down, the
call raises. A silent fallback to a hosted API would mean the paper's latency
table, its cost claims, and its "runs entirely offline" property could all be
quietly false, and nothing in the output would show it. Backend identity is
recorded on every response so it can be stamped into results rows.
"""

from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import requests

from core.config import Config
from core.logging_utils import get_logger

log = get_logger(__name__)


class LLMError(RuntimeError):
    """Raised when a backend cannot produce a completion."""


@dataclass
class LLMResponse:
    """A completion plus the provenance the results tables need.

    Attributes:
        text: The raw model output.
        backend: ``"ollama"`` or ``"groq"``.
        model: Model identifier as the backend reported it.
        latency_ms: Wall-clock time for the call.
        prompt_tokens: Prompt token count where the backend reports one.
        completion_tokens: Completion token count where reported.
        model_digest: Content digest of the weights, when the backend exposes
            one. Ollama does; it pins exactly which weights produced a number.
    """

    text: str
    backend: str
    model: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    model_digest: str | None = None

    def provenance(self) -> dict[str, Any]:
        """Fields to stamp into a results row."""
        return {
            "llm_backend": self.backend, "llm_model": self.model,
            "llm_model_digest": self.model_digest, "llm_latency_ms": round(self.latency_ms, 1),
            "llm_prompt_tokens": self.prompt_tokens, "llm_completion_tokens": self.completion_tokens,
        }


class LLMBackend(ABC):
    """Interface every backend implements."""

    name: str = "abstract"

    @abstractmethod
    def complete(self, prompt: str, *, system: str | None = None,
                 json_mode: bool = False) -> LLMResponse:
        """Return a completion for ``prompt``.

        Args:
            system: Optional system instruction.
            json_mode: Ask the backend to constrain output to valid JSON where
                it supports doing so. This is a hint, not a guarantee; callers
                must still validate.

        Raises:
            LLMError: on any transport, protocol, or availability failure.
        """

    @abstractmethod
    def health(self) -> dict[str, Any]:
        """Return liveness information, or raise :class:`LLMError`."""


class OllamaBackend(LLMBackend):
    """Local Ollama server. The default, and the one the paper's numbers use."""

    name = "ollama"

    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg
        env_var = str(cfg.get("llm.ollama.host_env", "OLLAMA_HOST"))
        self.host = os.environ.get(env_var) or str(cfg.get("llm.ollama.default_host",
                                                           "http://localhost:11434"))
        self.host = self.host.rstrip("/")
        self.model = str(cfg.require("llm.ollama.model"))
        self.timeout_s = float(cfg.get("llm.timeout_s", 180))
        self.temperature = float(cfg.get("llm.temperature", 0.0))
        self.max_tokens = int(cfg.get("llm.max_tokens", 1024))

    def health(self) -> dict[str, Any]:
        """Confirm the server is up and the configured model is pulled.

        Raises:
            LLMError: with the exact remediation command, when the server is
                unreachable or the model is not present.
        """
        try:
            response = requests.get(f"{self.host}/api/tags", timeout=10)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise LLMError(
                f"cannot reach Ollama at {self.host}: {exc}\n"
                f"Start it with:\n    ollama serve\n"
                f"Then confirm the model is available:\n    ollama pull {self.model}"
            ) from exc

        available = [m.get("name", "") for m in response.json().get("models", [])]
        if self.model not in available:
            raise LLMError(
                f"Ollama is running at {self.host} but model {self.model!r} is not pulled.\n"
                f"Available: {', '.join(available) or '(none)'}\n"
                f"Pull it with:\n    ollama pull {self.model}"
            )
        digest = next((m.get("digest") for m in response.json().get("models", [])
                       if m.get("name") == self.model), None)
        return {"backend": self.name, "host": self.host, "model": self.model, "digest": digest}

    def complete(self, prompt: str, *, system: str | None = None,
                 json_mode: bool = False) -> LLMResponse:
        """Return a completion for ``prompt``."""
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens,
                        "seed": int(self._cfg.get("seed", 42))},
        }
        if system:
            payload["system"] = system
        if json_mode:
            payload["format"] = "json"

        started = time.perf_counter()
        try:
            response = requests.post(f"{self.host}/api/generate", json=payload,
                                     timeout=self.timeout_s)
            response.raise_for_status()
            body = response.json()
        except requests.RequestException as exc:
            raise LLMError(
                f"Ollama request failed against {self.host} (model {self.model}): {exc}\n"
                f"This is not retried against a hosted backend by design; fix the local "
                f"server or set llm.backend: groq explicitly."
            ) from exc
        except ValueError as exc:
            raise LLMError(f"Ollama returned a non-JSON body: {exc}") from exc

        latency_ms = (time.perf_counter() - started) * 1000.0
        return LLMResponse(
            text=body.get("response", ""), backend=self.name, model=self.model,
            latency_ms=latency_ms, prompt_tokens=body.get("prompt_eval_count"),
            completion_tokens=body.get("eval_count"),
        )


class GroqBackend(LLMBackend):
    """Hosted Groq, used for the stronger-model arm of Ablation 6."""

    name = "groq"

    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg
        self.api_key_env = str(cfg.get("llm.groq.api_key_env", "GROQ_API_KEY"))
        self.api_key = os.environ.get(self.api_key_env, "")
        self.model = str(cfg.require("llm.groq.model"))
        self.base_url = str(cfg.get("llm.groq.base_url",
                                    "https://api.groq.com/openai/v1")).rstrip("/")
        self.timeout_s = float(cfg.get("llm.timeout_s", 180))
        self.temperature = float(cfg.get("llm.temperature", 0.0))
        self.max_tokens = int(cfg.get("llm.max_tokens", 1024))

    def health(self) -> dict[str, Any]:
        """Liveness information, or raise :class:`LLMError`."""
        if not self.api_key:
            raise LLMError(
                f"{self.api_key_env} is not set, so the Groq backend cannot be used.\n"
                f"Add it to .env (see .env.example), or keep llm.backend: ollama."
            )
        return {"backend": self.name, "model": self.model, "base_url": self.base_url}

    def complete(self, prompt: str, *, system: str | None = None,
                 json_mode: bool = False) -> LLMResponse:
        """Return a completion for ``prompt``."""
        self.health()
        messages = ([{"role": "system", "content": system}] if system else [])
        messages.append({"role": "user", "content": prompt})
        payload: dict[str, Any] = {
            "model": self.model, "messages": messages,
            "temperature": self.temperature, "max_tokens": self.max_tokens,
            "seed": int(self._cfg.get("seed", 42)),
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        started = time.perf_counter()
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions", json=payload,
                headers={"Authorization": f"Bearer {self.api_key}"}, timeout=self.timeout_s,
            )
            response.raise_for_status()
            body = response.json()
        except requests.RequestException as exc:
            raise LLMError(f"Groq request failed (model {self.model}): {exc}") from exc
        except ValueError as exc:
            raise LLMError(f"Groq returned a non-JSON body: {exc}") from exc

        latency_ms = (time.perf_counter() - started) * 1000.0
        usage = body.get("usage", {})
        return LLMResponse(
            text=body["choices"][0]["message"]["content"], backend=self.name,
            model=body.get("model", self.model), latency_ms=latency_ms,
            prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
        )


_BACKENDS: dict[str, type[LLMBackend]] = {"ollama": OllamaBackend, "groq": GroqBackend}


def get_backend(cfg: Config, name: str | None = None) -> LLMBackend:
    """Construct the configured backend.

    Args:
        name: Overrides ``llm.backend``. The evaluation harness uses this to
            run the judge on a different model from the one under test.

    Raises:
        LLMError: if the named backend does not exist.
    """
    backend_name = str(name or cfg.get("llm.backend", "ollama")).lower()
    if backend_name not in _BACKENDS:
        raise LLMError(f"unknown llm.backend: {backend_name!r} (expected one of {sorted(_BACKENDS)})")
    return _BACKENDS[backend_name](cfg)


def groq_available(cfg: Config) -> bool:
    """True when a Groq key is present.

    The ablation runner calls this to decide between running the Groq arm and
    recording ``SKIPPED: no GROQ_API_KEY``. It never invents a number for a
    backend it could not reach.
    """
    return bool(os.environ.get(str(cfg.get("llm.groq.api_key_env", "GROQ_API_KEY")), ""))


def extract_json(text: str) -> dict[str, Any]:
    """Pull the first JSON object out of a model response.

    Small instruction-tuned models wrap JSON in prose or fenced code blocks
    even when told not to. Rather than fail the whole generation on that, this
    recovers the object by scanning for balanced braces outside string
    literals. Callers still validate the parsed result against the schema.

    Raises:
        ValueError: if no parseable JSON object is present.
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = [ln for ln in stripped.splitlines() if not ln.strip().startswith("```")]
        stripped = "\n".join(lines).strip()

    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = stripped.find("{")
    while start != -1:
        depth, in_string, escaped = 0, False, False
        for i in range(start, len(stripped)):
            ch = stripped[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        candidate = json.loads(stripped[start:i + 1])
                        if isinstance(candidate, dict):
                            return candidate
                    except json.JSONDecodeError:
                        break
        start = stripped.find("{", start + 1)

    raise ValueError(f"no JSON object found in model output: {text[:200]!r}")
