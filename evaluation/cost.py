"""Cost ledger — every API call this project makes is logged here.

Two things depend on this module being right:

1. The **project total** reported in results/summary.md.
2. The **cost-reduction axis of the Pareto curve** -- the deliverable. Cost
   reduction is not "percentage of queries routed small"; it is the dollar
   difference between the routed system and the always-large baseline, and that
   requires real per-call token counts, not estimates.

Design decisions
----------------
* **Measured, not assumed.** Token counts come from the provider's `usage`
  response, never from a client-side estimator. FrugalGPT's cost figures are
  hard to reproduce partly because the cost model is implicit; ours is a file.
* **Append-only JSONL.** A crashed run keeps every call it already paid for.
* **Date-aware pricing.** Promotional rates expire. `price_for()` selects the
  tier applicable at the timestamp of the call, so a run that straddles an
  expiry is priced correctly instead of uniformly.
* **Unverified rates are tracked, not silently trusted.** `unverified_models()`
  reports any model whose rate has not been confirmed, and the summary script
  refuses to publish a total that depends on one without saying so.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
PRICING_PATH = ROOT / "models" / "configs" / "pricing.json"
DEFAULT_LEDGER = ROOT / "data" / "cost_log.jsonl"


# ---------------------------------------------------------------------- #
# pricing
# ---------------------------------------------------------------------- #
_PRICING_CACHE: dict[str, Any] | None = None


def _pricing() -> dict[str, Any]:
    global _PRICING_CACHE
    if _PRICING_CACHE is None:
        _PRICING_CACHE = json.loads(PRICING_PATH.read_text(encoding="utf-8"))
    return _PRICING_CACHE


class UnknownModelPricing(KeyError):
    """Raised rather than defaulting to zero. A silent $0 would understate the
    always-large baseline and inflate the reported cost reduction."""


def price_for(model: str, at: datetime | None = None) -> tuple[float, float]:
    """Return (input_usd_per_mtok, output_usd_per_mtok) applicable at `at`."""
    entry = _pricing()["models"].get(model)
    if entry is None:
        raise UnknownModelPricing(
            f"No pricing for {model!r}. Add it to models/configs/pricing.json — "
            "cost figures must not be silently estimated."
        )
    promo = entry.get("promotional")
    if promo:
        when = (at or datetime.now(timezone.utc)).date()
        if when <= date.fromisoformat(promo["until"]):
            return float(promo["input"]), float(promo["output"])
    return float(entry["input"]), float(entry["output"])


def is_verified(model: str) -> bool:
    entry = _pricing()["models"].get(model)
    return bool(entry and entry.get("verified"))


def estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    at: datetime | None = None,
) -> float:
    in_rate, out_rate = price_for(model, at)
    return (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000


# ---------------------------------------------------------------------- #
# ledger
# ---------------------------------------------------------------------- #
@dataclass
class CostRecord:
    """One API call."""

    timestamp: str
    stage: str            # "inference" | "judge" | "probe" | ...
    role: str             # "small" | "large" | "judge"
    model: str
    provider: str
    query_id: str | None
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    ok: bool = True
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class CostLedger:
    """Append-only ledger over data/cost_log.jsonl."""

    def __init__(self, path: str | Path = DEFAULT_LEDGER):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        *,
        stage: str,
        role: str,
        model: str,
        provider: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        query_id: str | None = None,
        ok: bool = True,
        error: str | None = None,
        **extra: Any,
    ) -> CostRecord:
        now = datetime.now(timezone.utc)
        rec = CostRecord(
            timestamp=now.isoformat(timespec="milliseconds"),
            stage=stage,
            role=role,
            model=model,
            provider=provider,
            query_id=query_id,
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            cost_usd=estimate_cost(model, input_tokens, output_tokens, at=now),
            latency_ms=float(latency_ms),
            ok=ok,
            error=error,
            extra=extra,
        )
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(rec)) + "\n")
        return rec

    # ------------------------------------------------------------------ #
    def records(self) -> Iterator[CostRecord]:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield CostRecord(**json.loads(line))

    def total_usd(self) -> float:
        return sum(r.cost_usd for r in self.records())

    def summary(self) -> dict[str, Any]:
        """Aggregate for results/summary.md item 8 (total project cost)."""
        by_model: dict[str, dict[str, float]] = {}
        by_stage: dict[str, float] = {}
        n = 0
        failures = 0
        for r in self.records():
            n += 1
            failures += 0 if r.ok else 1
            m = by_model.setdefault(
                r.model,
                {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
            )
            m["calls"] += 1
            m["input_tokens"] += r.input_tokens
            m["output_tokens"] += r.output_tokens
            m["cost_usd"] += r.cost_usd
            by_stage[r.stage] = by_stage.get(r.stage, 0.0) + r.cost_usd
        return {
            "n_calls": n,
            "n_failed_calls": failures,
            "total_usd": round(sum(v["cost_usd"] for v in by_model.values()), 6),
            "by_model": by_model,
            "by_stage": by_stage,
            "unverified_pricing": sorted(
                m for m in by_model if not is_verified(m)
            ),
        }


def unverified_models(models: list[str]) -> list[str]:
    return [m for m in models if not is_verified(m)]
