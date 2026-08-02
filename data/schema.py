"""Canonical data schema for RouteSmith.

Every benchmark loader emits `RoutingExample` objects. The record is populated in
stages by the pipeline and round-trips through JSONL at each stage boundary, so a
crash in (say) inference never costs the earlier stages' work.

Stage ownership of fields:
    1.1 loaders        -> query_id, query, reference_answer, category,
                          source_benchmark, metadata
    1.2 inference      -> small_model_response, large_model_response,
                          plus latency/token metadata
    1.3 labeling       -> small_model_quality, large_model_quality,
                          quality_acceptable, plus label provenance metadata
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable, Iterator


# Fields that are populated by later stages and are therefore allowed to be
# absent/sentinel when a loader emits a record.
_UNSET_FLOAT = float("nan")


@dataclass
class RoutingExample:
    """One query plus everything we know about how the two models handled it."""

    query_id: str
    query: str
    reference_answer: str | None
    category: str
    source_benchmark: str

    # --- stage 1.2: dual-model inference ---
    small_model_response: str = ""
    large_model_response: str = ""

    # --- stage 1.3: quality labeling ---
    # Quality is stored on a normalized 1-5 scale for every benchmark so the
    # objective (exact-match) and subjective (judge) tiers are commensurable.
    # See docs in evaluation/label.py for the mapping rationale.
    small_model_quality: float = _UNSET_FLOAT
    large_model_quality: float = _UNSET_FLOAT
    quality_acceptable: bool | None = None

    metadata: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    # serialization
    # ------------------------------------------------------------------ #
    def to_json(self) -> str:
        d = asdict(self)
        # NaN is not valid JSON; emit null and restore on read.
        for k in ("small_model_quality", "large_model_quality"):
            if d[k] != d[k]:  # NaN check
                d[k] = None
        return json.dumps(d, ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RoutingExample":
        known = {f.name for f in fields(cls)}
        unknown = {k: v for k, v in d.items() if k not in known}
        kwargs = {k: v for k, v in d.items() if k in known}
        for k in ("small_model_quality", "large_model_quality"):
            if kwargs.get(k) is None:
                kwargs[k] = _UNSET_FLOAT
        kwargs.setdefault("metadata", {})
        if unknown:
            # Never silently drop data that a future stage may need.
            kwargs["metadata"] = {**unknown, **kwargs["metadata"]}
        return cls(**kwargs)

    # ------------------------------------------------------------------ #
    # convenience
    # ------------------------------------------------------------------ #
    @property
    def has_responses(self) -> bool:
        return bool(self.small_model_response) and bool(self.large_model_response)

    @property
    def has_label(self) -> bool:
        return self.quality_acceptable is not None


# ---------------------------------------------------------------------- #
# JSONL helpers
# ---------------------------------------------------------------------- #
def write_jsonl(examples: Iterable[RoutingExample], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(ex.to_json() + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[RoutingExample]:
    return list(iter_jsonl(path))


def iter_jsonl(path: str | Path) -> Iterator[RoutingExample]:
    path = Path(path)
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield RoutingExample.from_dict(json.loads(line))


def append_jsonl(example: RoutingExample, path: str | Path) -> None:
    """Append a single record. Used by long-running inference loops so that an
    interrupted run keeps everything completed so far."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(example.to_json() + "\n")
