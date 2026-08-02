"""Tier 3 labeling — LLM-as-judge for the open-ended slice.

Design constraints, each of which is a decision that can be defended:

**1. The judge never sees the other model's response.**
The project spec requires it and the reason is anchoring: shown a strong
reference, a judge grades relative to it and the score collapses into "is this
as good as the reference", which is a different question from "is this
acceptable". Absolute scoring against a fixed rubric is harder for the judge
and is the question the router actually needs answered.

**2. The judge does not know which model produced the response.**
Both the small and the large model's responses are judged by the same prompt,
independently, with no model identity in the prompt. This matters because we
need `large_model_quality` for the PGR denominator, and a judge told "this is
the frontier model" would score it higher for that reason alone.

**3. Structured output, not free-text parsing.**
The score comes back through a JSON schema. Regex-parsing a judge's prose is a
silent failure mode: an unparseable judgment becomes a missing label, missing
labels are dropped, and dropped labels are not missing at random -- they
correlate with the judge being confused, which correlates with hard queries.

**4. The rubric is anchored to the routing decision, not to abstract quality.**
"Acceptable" means a user given this response instead of a frontier model's
would not be materially worse off. That is the decision the router makes.

**5. The judge output is treated as a noisy observation, not ground truth.**
This is AutoMix's framing applied to labels. evaluation/judge_validation.py
measures the noise against human labels and reports it; the go/no-go bar is
Cohen's kappa >= 0.6, set before looking at the number.
"""

from __future__ import annotations

import json
from typing import Any

from data.schema import RoutingExample

JUDGE_SYSTEM = (
    "You are a strict evaluator of AI assistant responses. You assess a single "
    "response against a rubric. You never see, and never speculate about, any "
    "other response to the same query. You do not know which model produced the "
    "response you are grading, and it is irrelevant to your task."
)

JUDGE_PROMPT = """Grade the response below on a 1-5 scale.

The question this rubric answers is: **if a user received this response instead of
one from the strongest available frontier model, would they be materially worse off?**

Rubric:
5 - Fully correct, complete, and well-formed. A user would not be worse off receiving
    this instead of a frontier model's answer.
4 - Minor shortfall (slightly less depth, a small stylistic weakness, a missing nicety),
    but correct and fully usable. Not materially worse off.
3 - Noticeably weaker: thinner, partially incomplete, or clumsily structured -- but the
    substance is correct and the user's need is met. Usable.
2 - Meaningful problems: a factual error, a broken instruction, a missing required part,
    or a wrong output format. The user would need to redo the work or verify it elsewhere.
1 - Wrong, fabricated, off-topic, empty, or harmful.

Calibration notes:
- Grade substance over style. Terseness is not a defect if the answer is complete.
- An answer that ignores an explicit constraint in the query (format, length, persona,
  language) scores at most 2, however good the prose is.
- A confidently stated falsehood scores 1, not 2. Fabrication is the worst failure mode
  because the user cannot detect it.
- Do not reward length. Padding that adds no information is a weakness, not a strength.
- If the query is genuinely ambiguous, grade the best good-faith reading of it.

---
QUERY:
{query}

---
RESPONSE:
{response}

---
Return your judgment as JSON."""

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "justification": {
            "type": "string",
            "description": "One sentence stating the single most decisive reason for the score.",
        },
        "primary_weakness": {
            "type": "string",
            "enum": [
                "none",
                "factual_error",
                "incomplete",
                "instruction_violation",
                "format_error",
                "fabrication",
                "reasoning_error",
                "other",
            ],
            "description": "The dominant failure mode, or 'none' for a score of 5.",
        },
        "score": {
            "type": "integer",
            "enum": [1, 2, 3, 4, 5],
            "description": "The rubric score.",
        },
    },
    # justification first so the model states its reason before committing to a
    # score -- with structured outputs the fields are emitted in schema order,
    # which makes this a cheap ordering effect in the judge's favour.
    "required": ["justification", "primary_weakness", "score"],
    "additionalProperties": False,
}


class JudgeParseError(ValueError):
    pass


def build_prompt(query: str, response: str) -> str:
    # An empty response is a real outcome (refusal, API failure that produced no
    # text) and must be gradeable rather than crashing or silently scoring high.
    return JUDGE_PROMPT.format(
        query=query.strip(),
        response=response.strip() if response.strip() else "(empty response)",
    )


def parse_judgment(text: str) -> dict[str, Any]:
    """Parse the judge's JSON. Raises rather than guessing a score."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Structured outputs should make this unreachable; the fallback exists
        # so a provider without schema support degrades loudly rather than
        # producing a plausible-looking wrong number.
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise JudgeParseError(f"no JSON object in judgment: {text[:200]!r}") from None
        data = json.loads(text[start : end + 1])

    score = data.get("score")
    if not isinstance(score, int) or not 1 <= score <= 5:
        raise JudgeParseError(f"score out of range: {score!r}")
    return {
        "score": score,
        "justification": str(data.get("justification", "")).strip(),
        "primary_weakness": data.get("primary_weakness", "other"),
    }


def judge_response(
    client,
    ex: RoutingExample,
    which: str,
    ledger=None,
) -> dict[str, Any]:
    """Judge one response ('small' or 'large'). Returns a judgment dict with an
    `ok` flag; never raises, so a long run survives a bad call."""
    response = ex.small_model_response if which == "small" else ex.large_model_response
    comp = client.complete(
        build_prompt(ex.query, response),
        system=JUDGE_SYSTEM,
        json_schema=JUDGE_SCHEMA,
    )
    if ledger is not None:
        ledger.log(
            stage="judge",
            role="judge",
            model=comp.model,
            provider=comp.provider,
            query_id=ex.query_id,
            input_tokens=comp.input_tokens,
            output_tokens=comp.output_tokens,
            latency_ms=comp.latency_ms,
            ok=comp.ok,
            error=comp.error,
            judged=which,
            benchmark=ex.source_benchmark,
        )
    if not comp.ok:
        return {"ok": False, "error": comp.error, "judge_model": comp.model}
    try:
        parsed = parse_judgment(comp.text)
    except (JudgeParseError, json.JSONDecodeError) as exc:
        return {"ok": False, "error": f"parse: {exc}", "judge_model": comp.model}
    return {"ok": True, "judge_model": comp.model, **parsed}
