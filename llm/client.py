"""Provider-agnostic completion client.

Two callers need to talk to an LLM: scripts/run_inference.py (generation) and
evaluation/judge.py (scoring). Both go through `LLMClient` so that latency and
token accounting are measured identically and land in one ledger.

Providers
---------
* ``anthropic`` — the official Anthropic SDK.
* ``openai`` / ``together`` / ``groq`` / ``fireworks`` / ``openrouter`` — the
  OpenAI SDK with a ``base_url`` override, which is how those providers
  document their own APIs. This is not an OpenAI-compatible shim standing in
  for Anthropic; Anthropic always goes through its own SDK.

Reproducibility caveat — read before quoting any number
-------------------------------------------------------
The project spec calls for ``temperature=0.0`` on both models. That is
achievable on the small model and **not** achievable on current Claude models,
which reject non-default ``temperature`` / ``top_p`` / ``top_k`` with a 400.

The consequence is asymmetric and must be stated in results/summary.md:
the small model's responses are reproducible; the large model's are not
bit-reproducible across reruns. Three mitigations:

1. Raw responses are cached to data/responses/ and every downstream stage reads
   the cache, so *within this project* every number is reproducible from stored
   artifacts even though a fresh generation run would differ.
2. The large model's quality enters the metrics only as an aggregate (the PGR
   denominator), where per-response sampling noise averages out.
3. Extended thinking is disabled, which removes the largest source of
   run-to-run variance in the response.

Do not "fix" this by adding ``temperature=0`` to the Anthropic path. It will
400, and the workaround is documentation, not a parameter.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

#: base_url for each OpenAI-protocol provider, and the env var holding its key.
_OPENAI_PROTOCOL: dict[str, tuple[str | None, str]] = {
    "openai": (None, "OPENAI_API_KEY"),
    "together": ("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "fireworks": ("https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}


class MissingCredentials(RuntimeError):
    pass


@dataclass
class Completion:
    text: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    stop_reason: str | None = None
    ok: bool = True
    error: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class LLMClient:
    """One model, one provider. Construct once and reuse — the underlying SDK
    clients hold connection pools."""

    def __init__(
        self,
        model: str,
        provider: str,
        *,
        max_tokens: int = 1024,
        temperature: float | None = None,
        thinking: str | None = None,
        effort: str | None = None,
        max_retries: int = 4,
    ):
        self.model = model
        self.provider = provider
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.thinking = thinking
        self.effort = effort
        self.max_retries = max_retries
        self._client = None

    # ------------------------------------------------------------------ #
    def _anthropic(self):
        if self._client is None:
            import anthropic

            # A bare constructor also picks up an `ant auth login` profile, so
            # an unset ANTHROPIC_API_KEY does not necessarily mean no creds.
            self._client = anthropic.Anthropic(max_retries=self.max_retries)
        return self._client

    def _openai_like(self):
        if self._client is None:
            from openai import OpenAI

            base_url, key_env = _OPENAI_PROTOCOL[self.provider]
            api_key = os.environ.get(key_env)
            if not api_key:
                raise MissingCredentials(
                    f"{key_env} is not set — required for provider {self.provider!r}."
                )
            self._client = OpenAI(
                api_key=api_key, base_url=base_url, max_retries=self.max_retries
            )
        return self._client

    # ------------------------------------------------------------------ #
    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> Completion:
        """Single-turn completion. Never raises on an API error — returns a
        `Completion` with ``ok=False`` so a long run records the failure and
        keeps going rather than losing every completed call."""
        max_tokens = max_tokens or self.max_tokens
        started = time.perf_counter()
        try:
            if self.provider == "anthropic":
                return self._complete_anthropic(
                    prompt, system, max_tokens, json_schema, started
                )
            return self._complete_openai(
                prompt, system, max_tokens, json_schema, started
            )
        except Exception as exc:  # noqa: BLE001 — deliberate: see docstring
            return Completion(
                text="",
                model=self.model,
                provider=self.provider,
                input_tokens=0,
                output_tokens=0,
                latency_ms=(time.perf_counter() - started) * 1000,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
            )

    # ------------------------------------------------------------------ #
    def _complete_anthropic(
        self,
        prompt: str,
        system: str | None,
        max_tokens: int,
        json_schema: dict[str, Any] | None,
        started: float,
    ) -> Completion:
        client = self._anthropic()

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system
        if self.thinking == "disabled":
            kwargs["thinking"] = {"type": "disabled"}
        elif self.thinking == "adaptive":
            kwargs["thinking"] = {"type": "adaptive"}

        output_config: dict[str, Any] = {}
        if self.effort:
            output_config["effort"] = self.effort
        if json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": json_schema}
        if output_config:
            kwargs["output_config"] = output_config

        # NOTE: temperature is deliberately never passed — see module docstring.

        resp = client.messages.create(**kwargs)
        latency_ms = (time.perf_counter() - started) * 1000

        # Safety classifiers can decline a request: HTTP 200, empty/partial
        # content, stop_reason == "refusal". Check before touching content.
        if resp.stop_reason == "refusal":
            details = getattr(resp, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            return Completion(
                text="",
                model=self.model,
                provider=self.provider,
                input_tokens=resp.usage.input_tokens,
                output_tokens=resp.usage.output_tokens,
                latency_ms=latency_ms,
                stop_reason="refusal",
                ok=False,
                error=f"refusal (category={category})",
            )

        text = "".join(b.text for b in resp.content if b.type == "text")
        return Completion(
            text=text,
            model=self.model,
            provider=self.provider,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            latency_ms=latency_ms,
            stop_reason=resp.stop_reason,
            ok=True,
        )

    # ------------------------------------------------------------------ #
    def _complete_openai(
        self,
        prompt: str,
        system: str | None,
        max_tokens: int,
        json_schema: dict[str, Any] | None,
        started: float,
    ) -> Completion:
        client = self._openai_like()

        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "judgment",
                    "schema": json_schema,
                    "strict": True,
                },
            }

        resp = client.chat.completions.create(**kwargs)
        latency_ms = (time.perf_counter() - started) * 1000
        choice = resp.choices[0]
        usage = resp.usage
        return Completion(
            text=choice.message.content or "",
            model=self.model,
            provider=self.provider,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_ms=latency_ms,
            stop_reason=choice.finish_reason,
            ok=True,
        )


# ---------------------------------------------------------------------- #
def from_role(role: str, config: dict[str, Any]) -> LLMClient:
    """Build a client from a `roles` entry of models/configs/models.json,
    with environment-variable overrides."""
    spec = config["roles"][role]
    env_prefix = f"ROUTESMITH_{role.upper()}"
    return LLMClient(
        model=os.environ.get(f"{env_prefix}_MODEL", spec["model"]),
        provider=os.environ.get(f"{env_prefix}_PROVIDER", spec["provider"]),
        max_tokens=int(spec.get("max_tokens", 1024)),
        temperature=spec.get("temperature"),
        thinking=spec.get("thinking"),
        effort=spec.get("effort"),
    )
