"""Turn graded/judged responses into the single label the router trains on.

The router is a binary classifier over one label: `quality_acceptable` --
"would the small model's answer have been good enough?". Everything upstream
exists to produce that field honestly.

Label precedence
----------------
1. **Objective grade** (MMLU letter match, MBPP execution). Ground truth. Wins
   over any judge score for that example, always.
2. **Human label** (Tier 2). Used for validating the judge, and as the label
   itself where it exists.
3. **LLM-judge score** (Tier 3). Everything else.

`metadata["label_source"]` records which tier produced the label, so any result
can be recomputed on the objective-only subset. That subset is the honest answer
to "how much of this rests on an LLM's opinion?" -- a question no prior routing
paper answers, and one an interviewer will ask.

The 1-5 scale for objective examples
------------------------------------
Objective outcomes are binary; projecting them onto 1-5 as {1, 5} is a
*convention for storage*, not a measurement, so that one field type covers both
slices. Nothing consumes the projected value as if it were a graded quality
score: system metrics use `quality_acceptable` for routing outcomes and the
quality-retention calculation reads the per-slice scale explicitly. Do not
average a projected 5 against a judged 4 and call the result a quality score.
"""

from __future__ import annotations

from typing import Any

from data.schema import RoutingExample

#: Judge/human scores at or above this are "acceptable". Set by the project
#: spec before any data was collected; changing it post hoc would be fitting the
#: threshold to the result.
ACCEPTABLE_THRESHOLD = 3

#: Projection of a binary objective outcome onto the stored 1-5 field.
OBJECTIVE_PASS_SCORE = 5.0
OBJECTIVE_FAIL_SCORE = 1.0


def _objective_score(correct: bool | None) -> float | None:
    if correct is None:
        return None
    return OBJECTIVE_PASS_SCORE if correct else OBJECTIVE_FAIL_SCORE


def apply_labels(ex: RoutingExample) -> str | None:
    """Fill in quality fields on one example from whatever evidence exists.

    Returns the label source used, or None if the example could not be labeled
    (which is itself information -- see `label_all`'s `n_unlabeled`).
    """
    obj = ex.metadata.get("objective_grade") or {}
    human = ex.metadata.get("human_label") or {}
    judged = ex.metadata.get("judge") or {}

    # --- small model: the label the router predicts -------------------- #
    source = None
    small_score: float | None = None
    acceptable: bool | None = None

    small_obj = obj.get("small", {}).get("correct")
    if small_obj is not None:
        small_score = _objective_score(small_obj)
        acceptable = bool(small_obj)
        source = "objective"
    elif human.get("score") is not None:
        small_score = float(human["score"])
        acceptable = small_score >= ACCEPTABLE_THRESHOLD
        source = "human"
    elif judged.get("small", {}).get("ok"):
        small_score = float(judged["small"]["score"])
        acceptable = small_score >= ACCEPTABLE_THRESHOLD
        source = "judge"

    # --- large model: the PGR denominator ------------------------------ #
    large_score: float | None = None
    large_obj = obj.get("large", {}).get("correct")
    if large_obj is not None:
        large_score = _objective_score(large_obj)
    elif judged.get("large", {}).get("ok"):
        large_score = float(judged["large"]["score"])

    if small_score is not None:
        ex.small_model_quality = small_score
    if large_score is not None:
        ex.large_model_quality = large_score
    ex.quality_acceptable = acceptable

    # The large model's acceptability is not a label the router predicts, but it
    # is required by the metrics: it is the ceiling that PGR is measured against,
    # and the reason quality retention is not simply "how often was the small
    # model right". The frontier model is not perfect, and a routed system that
    # matches an imperfect ceiling has still recovered 100% of the gap.
    if large_obj is not None:
        ex.metadata["large_acceptable"] = bool(large_obj)
    elif judged.get("large", {}).get("ok"):
        ex.metadata["large_acceptable"] = (
            float(judged["large"]["score"]) >= ACCEPTABLE_THRESHOLD
        )
    if source:
        ex.metadata["label_source"] = source
        # The scale the stored score lives on. Read this before averaging.
        ex.metadata["label_scale"] = (
            "binary_projected" if source == "objective" else "rubric_1_5"
        )
    return source


def label_all(examples: list[RoutingExample]) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "n": len(examples),
        "n_unlabeled": 0,
        "by_source": {},
        "acceptability": {},
        "missing_large_quality": 0,
    }
    per_bench: dict[str, dict[str, int]] = {}

    for ex in examples:
        source = apply_labels(ex)
        if source is None:
            stats["n_unlabeled"] += 1
            continue
        stats["by_source"][source] = stats["by_source"].get(source, 0) + 1
        if ex.large_model_quality != ex.large_model_quality:  # NaN
            stats["missing_large_quality"] += 1
        b = per_bench.setdefault(
            ex.source_benchmark, {"n": 0, "acceptable": 0}
        )
        b["n"] += 1
        b["acceptable"] += int(bool(ex.quality_acceptable))

    labeled = [e for e in examples if e.quality_acceptable is not None]
    n_acc = sum(1 for e in labeled if e.quality_acceptable)
    stats["acceptability"] = {
        "overall": {
            "n": len(labeled),
            "acceptable": n_acc,
            "rate": round(n_acc / len(labeled), 4) if labeled else None,
        },
        "by_benchmark": {
            k: {**v, "rate": round(v["acceptable"] / v["n"], 4) if v["n"] else None}
            for k, v in per_bench.items()
        },
    }
    return stats


# ---------------------------------------------------------------------- #
def checkpoint_verdict(rate: float | None) -> tuple[str, str]:
    """The Phase 1.3 checkpoint from the project spec, encoded so the decision
    is made by a rule rather than by whichever answer is convenient.

    Below 30%: the small model is too weak -- almost everything must be routed
    large, and the router has nothing to learn.
    Above 90%: the small model is strong enough that routing buys nothing; the
    Pareto curve would be flat and the project would have no finding.
    """
    if rate is None:
        return "UNKNOWN", "No labeled examples."
    pct = rate * 100
    if rate > 0.90:
        return "FAIL", (
            f"Small model acceptable on {pct:.1f}% of queries (>90%). There is almost "
            "nothing to route. Use a weaker small model or a harder benchmark before "
            "proceeding to Phase 2."
        )
    if rate < 0.30:
        return "FAIL", (
            f"Small model acceptable on {pct:.1f}% of queries (<30%). The small model "
            "is too weak to be worth routing to. Use a stronger small model before "
            "proceeding to Phase 2."
        )
    if 0.50 <= rate <= 0.75:
        return "PASS", f"Small model acceptable on {pct:.1f}% -- in the target 50-75% band."
    return "MARGINAL", (
        f"Small model acceptable on {pct:.1f}% -- outside the 50-75% sweet spot but "
        "inside the usable 30-90% range. Proceed, and state the class imbalance as a "
        "limitation in results/summary.md."
    )
