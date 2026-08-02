"""MBPP loader — execution-graded code generation (Tier 1 labeling).

Why MBPP rather than HumanEval
------------------------------
HumanEval is 164 problems and is the single most contaminated code benchmark in
open weights training data. MBPP-sanitized is 427 hand-verified problems, which
is both larger and marginally less saturated. Contamination still matters and is
disclosed as a limitation in results/summary.md -- it inflates small-model
acceptability, which biases the routing problem toward "route everything small."
The Phase 1.3 checkpoint (50-75% acceptability) is the guard against that.

Grading is by execution against the benchmark's own asserts, so the label for
this slice is as close to ground truth as this project gets: no judge, no
proxy metric, no human. See evaluation/grade_objective.py.

Prompt format
-------------
The asserts are shown to the model. This is the standard MBPP convention and it
is also the honest one: without them the function name is unknowable and the
tests fail for a reason that has nothing to do with model capability.
"""

from __future__ import annotations

from typing import Any

from data.loaders.base import BenchmarkLoader
from data.schema import RoutingExample

_TEMPLATE = """{text}

Your code must satisfy these tests:
{tests}

Respond with a single Python code block containing the complete function definition. Do not include the tests in your response."""


class MBPPLoader(BenchmarkLoader):
    name = "mbpp"
    label_tier = "objective"
    category = "coding"

    #: MBPP-sanitized is small, so we pool every split rather than using one.
    #: There is no training on MBPP here -- the router's split is drawn later,
    #: across the pooled dataset -- so the benchmark's own split boundaries
    #: carry no meaning for us.
    SPLITS = ("train", "test", "validation", "prompt")

    def __init__(self, config: str = "sanitized"):
        self.config = config

    def _raw_records(self) -> list[dict[str, Any]]:
        from datasets import load_dataset

        rows: list[dict[str, Any]] = []
        for split in self.SPLITS:
            try:
                ds = load_dataset(
                    "google-research-datasets/mbpp", self.config, split=split
                )
            except ValueError:
                continue
            for r in ds:
                d = dict(r)
                d["_split"] = split
                rows.append(d)
        return rows

    def _stratum(self, row: dict[str, Any]) -> str:
        """MBPP has no topic labels. Stratify on problem length as a crude
        difficulty proxy so a small sample does not end up all one-liners."""
        n_tests = len(row.get("test_list") or [])
        ref_lines = len((row.get("code") or "").strip().splitlines())
        if ref_lines <= 4:
            bucket = "short"
        elif ref_lines <= 10:
            bucket = "medium"
        else:
            bucket = "long"
        return f"{bucket}-{min(n_tests, 3)}tests"

    def _to_example(self, row: dict[str, Any]) -> RoutingExample:
        # "sanitized" uses `prompt`; "full" uses `text`.
        text = (row.get("prompt") or row.get("text") or "").strip()
        tests = list(row.get("test_list") or [])
        test_imports = list(row.get("test_imports") or [])
        query = _TEMPLATE.format(text=text, tests="\n".join(tests))
        return RoutingExample(
            query_id=self._make_id(self.config, row["task_id"]),
            query=query,
            reference_answer=row.get("code"),
            category=self.category,
            source_benchmark=self.name,
            metadata={
                "task_id": int(row["task_id"]),
                "domain": "code",
                "test_list": tests,
                "test_imports": test_imports,
                "mbpp_split": row.get("_split"),
                "grader": "python_exec",
            },
        )
