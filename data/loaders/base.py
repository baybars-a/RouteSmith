"""Loader base class and shared sampling utilities.

Design notes
------------
Every loader turns a public benchmark into `RoutingExample` records with a
*fully rendered prompt* in `.query`. Rendering happens here, not at inference
time, because the router must see exactly the string the models see -- if the
feature extractor scored a different string than the model consumed, every
feature-importance claim downstream would be invalid.

Sampling is stratified and seeded. `metadata["strata"]` records which stratum
each example came from so Phase 3 can stratify the train/val/test split on the
same key.
"""

from __future__ import annotations

import hashlib
import random
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Any, Iterable, Sequence

from data.schema import RoutingExample


class BenchmarkLoader(ABC):
    """Base class for benchmark loaders."""

    #: short slug written to `source_benchmark`
    name: str = ""
    #: "objective" -> gradable without an LLM judge (Tier 1);
    #: "subjective" -> needs the judge (Tier 3)
    label_tier: str = "subjective"
    #: coarse task type written to `category`
    category: str = ""

    @abstractmethod
    def _raw_records(self) -> list[dict[str, Any]]:
        """Return the raw benchmark rows, unsampled."""

    @abstractmethod
    def _to_example(self, row: dict[str, Any]) -> RoutingExample:
        """Convert one raw row into a fully rendered RoutingExample."""

    @abstractmethod
    def _stratum(self, row: dict[str, Any]) -> str:
        """Stratification key for sampling (e.g. MMLU subject, MT-Bench category)."""

    # ------------------------------------------------------------------ #
    def load(self, n: int | None = None, seed: int = 0) -> list[RoutingExample]:
        rows = self._raw_records()
        if n is not None and n < len(rows):
            rows = stratified_sample(rows, key=self._stratum, n=n, seed=seed)
        examples = []
        for row in rows:
            ex = self._to_example(row)
            ex.metadata.setdefault("strata", self._stratum(row))
            ex.metadata.setdefault("label_tier", self.label_tier)
            examples.append(ex)
        return examples

    # ------------------------------------------------------------------ #
    def _make_id(self, *parts: Any) -> str:
        """Stable, content-derived id so re-running a loader with a different
        sample size never renumbers an example that is already labeled."""
        raw = "|".join(str(p) for p in parts)
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
        return f"{self.name}-{digest}"


def stratified_sample(
    rows: Sequence[dict[str, Any]],
    key,
    n: int,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Sample `n` rows spread as evenly as possible across strata.

    Largest-remainder allocation: every stratum gets floor(n/k), then the
    remainder goes to the strata with the most rows available. Deterministic
    given `seed`.
    """
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[str(key(row))].append(row)

    rng = random.Random(seed)
    for b in buckets.values():
        rng.shuffle(b)

    strata = sorted(buckets)
    base, remainder = divmod(n, len(strata))
    quota = {s: min(base, len(buckets[s])) for s in strata}

    # Hand out the remainder (and any shortfall from small strata) to whichever
    # strata still have rows left, largest pool first.
    shortfall = n - sum(quota.values())
    while shortfall > 0:
        candidates = [s for s in strata if len(buckets[s]) > quota[s]]
        if not candidates:
            break
        candidates.sort(key=lambda s: len(buckets[s]) - quota[s], reverse=True)
        for s in candidates[:shortfall]:
            quota[s] += 1
        shortfall = n - sum(quota.values())

    out: list[dict[str, Any]] = []
    for s in strata:
        out.extend(buckets[s][: quota[s]])
    rng.shuffle(out)
    return out


def dedupe(examples: Iterable[RoutingExample]) -> list[RoutingExample]:
    """Drop exact-duplicate queries, keeping the first occurrence.

    Benchmarks overlap more than people expect; a duplicated query that lands on
    both sides of the train/test split silently inflates every reported number.
    """
    seen: set[str] = set()
    out = []
    for ex in examples:
        fp = hashlib.sha1(ex.query.strip().lower().encode("utf-8")).hexdigest()
        if fp in seen:
            continue
        seen.add(fp)
        out.append(ex)
    return out
