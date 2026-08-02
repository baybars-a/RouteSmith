"""MMLU loader — objective knowledge benchmark (Tier 1 labeling).

Why MMLU is in the mix
----------------------
RouteLLM's own results show that its strongest headline (MT Bench, CPT(50%) =
13.4%) comes from its noisiest labels, while the objective benchmarks land near
CPT(50%) ~= 35%. Any routing result that rests only on LLM-judge scores is
resting on an unvalidated label. MMLU gives us a slice of the dataset where the
label is not a judgment at all -- the answer is A, B, C, or D.

MMLU also exercises the *knowledge demand* feature family (entity rarity,
domain, temporal reference) more sharply than open-ended prompts do: a 7B model
usually fails MMLU questions because it does not know the fact, not because it
mangled the instruction.

Prompt format
-------------
Zero-shot, letter-answer-forced. Zero-shot rather than the conventional 5-shot
because the router is meant to predict small-model quality *as deployed*, and
nobody deploys a 5-shot MMLU harness in a product. The 5-shot convention exists
to make base models comparable; we are routing instruction-tuned chat models.
This lowers absolute accuracy for both models, which is fine -- what matters is
the gap and where it falls, not the leaderboard number.
"""

from __future__ import annotations

from typing import Any

from data.loaders.base import BenchmarkLoader
from data.schema import RoutingExample

# MMLU's 57 subjects roll up into 4 coarse domains. Used as a feature and for
# reporting, not for sampling (we stratify on the finer subject key).
_STEM = {
    "abstract_algebra", "anatomy", "astronomy", "college_biology",
    "college_chemistry", "college_computer_science", "college_mathematics",
    "college_physics", "computer_security", "conceptual_physics",
    "electrical_engineering", "elementary_mathematics", "high_school_biology",
    "high_school_chemistry", "high_school_computer_science",
    "high_school_mathematics", "high_school_physics",
    "high_school_statistics", "machine_learning",
}
_HUMANITIES = {
    "formal_logic", "high_school_european_history", "high_school_us_history",
    "high_school_world_history", "international_law", "jurisprudence",
    "logical_fallacies", "moral_disputes", "moral_scenarios", "philosophy",
    "prehistory", "professional_law", "world_religions",
}
_SOCIAL = {
    "econometrics", "high_school_geography",
    "high_school_government_and_politics", "high_school_macroeconomics",
    "high_school_microeconomics", "high_school_psychology", "human_sexuality",
    "professional_psychology", "public_relations", "security_studies",
    "sociology", "us_foreign_policy",
}

_LETTERS = ["A", "B", "C", "D"]

_TEMPLATE = """{question}

A. {a}
B. {b}
C. {c}
D. {d}

Answer with the single letter of the correct option, then a brief justification."""


def _domain(subject: str) -> str:
    if subject in _STEM:
        return "stem"
    if subject in _HUMANITIES:
        return "humanities"
    if subject in _SOCIAL:
        return "social_science"
    return "other"


class MMLULoader(BenchmarkLoader):
    name = "mmlu"
    label_tier = "objective"
    category = "knowledge"

    def __init__(self, split: str = "test"):
        self.split = split

    def _raw_records(self) -> list[dict[str, Any]]:
        from datasets import load_dataset

        ds = load_dataset("cais/mmlu", "all", split=self.split)
        return [dict(r) for r in ds]

    def _stratum(self, row: dict[str, Any]) -> str:
        return row["subject"]

    def _to_example(self, row: dict[str, Any]) -> RoutingExample:
        choices = list(row["choices"])
        # `answer` is a ClassLabel index into A/B/C/D.
        answer_idx = int(row["answer"])
        query = _TEMPLATE.format(
            question=row["question"].strip(),
            a=choices[0], b=choices[1], c=choices[2], d=choices[3],
        )
        return RoutingExample(
            query_id=self._make_id(row["subject"], row["question"]),
            query=query,
            reference_answer=_LETTERS[answer_idx],
            category=self.category,
            source_benchmark=self.name,
            metadata={
                "subject": row["subject"],
                "domain": _domain(row["subject"]),
                "choices": choices,
                "answer_index": answer_idx,
                # Grading contract consumed by evaluation/grade_objective.py
                "grader": "mcq_letter",
                "mmlu_split": self.split,
            },
        )
