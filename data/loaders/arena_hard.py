"""Arena-Hard v0.1 loader — open-ended hard prompts (Tier 3 labeling).

Why Arena-Hard and not MT-Bench
-------------------------------
The project prompt lists both. Arena-Hard wins on two counts:

1. **Size.** MT-Bench is 80 questions (160 turns). Arena-Hard is 500 prompts.
   With 80 examples the open-ended slice would be too small to split
   train/val/test and still say anything, and it would be dwarfed by the ~850
   objective examples.
2. **Difficulty and separation.** Arena-Hard prompts were selected from real
   Chatbot Arena traffic specifically for their ability to separate strong from
   weak models. That is exactly the property a routing dataset needs -- a
   benchmark where both models succeed carries no routing signal at all.

MT-Bench's other problem is structural: it is multi-turn, and RouteSmith routes
on a single query with no conversation state. Using only turn 1 would discard
half the benchmark and change what it measures.

Arena-Hard ships topic `cluster` labels (~250 clusters over 500 prompts), which
we use as the stratification key so a subsample stays topically spread.

This slice carries no reference answer and no objective grader -- it is the
part of the dataset that depends on the LLM judge, and therefore the part whose
validity rests on the human-vs-judge agreement measured in Phase 1.3.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

from data.loaders.base import BenchmarkLoader
from data.schema import RoutingExample

_QUESTION_URL = (
    "https://raw.githubusercontent.com/lmarena/arena-hard-auto/main/"
    "data/arena-hard-v0.1/question.jsonl"
)
_CACHE = Path(__file__).resolve().parents[1] / "raw" / "arena_hard_v0.1.jsonl"


class ArenaHardLoader(BenchmarkLoader):
    name = "arena_hard"
    label_tier = "subjective"
    category = "open_ended"

    def __init__(self, url: str = _QUESTION_URL, cache: Path = _CACHE):
        self.url = url
        self.cache = Path(cache)

    def _raw_records(self) -> list[dict[str, Any]]:
        if not self.cache.exists():
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(self.url, timeout=60) as resp:
                self.cache.write_bytes(resp.read())
        rows = []
        with self.cache.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    def _stratum(self, row: dict[str, Any]) -> str:
        return row.get("cluster") or "unclustered"

    def _to_example(self, row: dict[str, Any]) -> RoutingExample:
        # v0.1 uses `prompt`; some releases use `turns: [{content: ...}]`.
        prompt = row.get("prompt")
        if prompt is None:
            turns = row.get("turns") or []
            first = turns[0] if turns else {}
            prompt = first.get("content") if isinstance(first, dict) else first
        prompt = (prompt or "").strip()

        return RoutingExample(
            query_id=self._make_id(row.get("uid") or row.get("question_id"), prompt[:64]),
            query=prompt,
            reference_answer=None,
            category=self.category,
            source_benchmark=self.name,
            metadata={
                "uid": row.get("uid"),
                "cluster": row.get("cluster"),
                "domain": "open_ended",
                "grader": "llm_judge",
            },
        )
