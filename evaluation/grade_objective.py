"""Tier 1 labeling — objective grading, no LLM judge involved.

Two graders, dispatched on `metadata["grader"]` set by the loader:

* ``mcq_letter``  — MMLU. Extract the chosen option letter from free-form text.
* ``python_exec`` — MBPP. Execute the generated code against the benchmark's
  own asserts in a subprocess.

Why this slice matters more than its size
-----------------------------------------
Every published router (RouteLLM, Hybrid LLM, FrugalGPT, AutoMix) reports
results on labels that were never validated against a human or a ground truth.
This slice is the part of RouteSmith's dataset where the label *is* the ground
truth. It anchors the judge: if the LLM judge disagrees with execution results
on MBPP, the judge is wrong, not the tests.

Answer extraction is a real source of measurement error
-------------------------------------------------------
A model that knows the answer but formats it unusually looks like a model that
does not know the answer, and that error lands squarely in the routing label.
`extract_mcq_letter` therefore tries several patterns in decreasing order of
confidence and returns ``None`` rather than guessing. Unparseable responses are
counted and reported (`grade_all` -> `n_unparseable`) instead of being silently
scored as wrong: a high unparseable rate is a bug in the harness, not a finding
about the model.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from data.schema import RoutingExample

# ---------------------------------------------------------------------- #
# MMLU: multiple-choice letter extraction
# ---------------------------------------------------------------------- #

# Ordered by confidence. The first match wins.
_MCQ_PATTERNS = [
    # "Answer: B", "The answer is (B)", "**B**"
    re.compile(r"\b(?:answer|choice|option)\s*(?:is)?\s*[:\-]?\s*\(?\*{0,2}([ABCD])\*{0,2}\)?\b", re.I),
    # A response that opens with the letter, which is what we asked for.
    re.compile(r"^\s*\*{0,2}\(?([ABCD])\)?\*{0,2}\s*(?:[.):\-]|\s|$)"),
    # "(C)" anywhere.
    re.compile(r"\(([ABCD])\)"),
    # Bolded lone letter.
    re.compile(r"\*\*([ABCD])\*\*"),
]


def extract_mcq_letter(response: str) -> str | None:
    """Return 'A'..'D', or None when no confident extraction is possible."""
    if not response or not response.strip():
        return None
    text = response.strip()

    for pat in _MCQ_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(1).upper()

    # Last resort: a bare letter on its own line anywhere in the response.
    for line in text.splitlines():
        line = line.strip().strip("*.:() ")
        if len(line) == 1 and line.upper() in "ABCD":
            return line.upper()
    return None


def grade_mcq(ex: RoutingExample, response: str) -> tuple[bool | None, dict[str, Any]]:
    picked = extract_mcq_letter(response)
    if picked is None:
        return None, {"extracted": None, "expected": ex.reference_answer}
    return picked == ex.reference_answer, {
        "extracted": picked,
        "expected": ex.reference_answer,
    }


# ---------------------------------------------------------------------- #
# MBPP: execution grading
# ---------------------------------------------------------------------- #
_CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)


def extract_code(response: str) -> str | None:
    """Pull the Python from a model response.

    Prefers a fenced block; falls back to the raw text when the model answered
    with bare code. Concatenates multiple blocks — models sometimes split a
    helper and the main function across two fences.
    """
    if not response or not response.strip():
        return None
    blocks = _CODE_BLOCK.findall(response)
    if blocks:
        return "\n\n".join(b.strip() for b in blocks)
    # Bare code heuristic: it must at least look like Python.
    text = response.strip()
    if re.search(r"^\s*(def|class|import|from)\s", text, re.M):
        return text
    return None


def run_python_tests(
    code: str,
    tests: list[str],
    test_imports: list[str] | None = None,
    timeout: float = 10.0,
) -> tuple[bool, str]:
    """Execute `code` then the asserts, in a separate process.

    Subprocess isolation is not a security sandbox — it is protection against
    the ordinary failure modes of generated code: infinite loops (killed by
    `timeout`), `sys.exit`, and segfaults, none of which an in-process `exec`
    survives. The code being run is model output on a public benchmark of
    self-contained functions, executed locally by the person who launched the
    run. If this were ever pointed at untrusted input it would need a real
    sandbox (container, seccomp), and that is stated as a limitation rather
    than quietly assumed away.
    """
    program = "\n".join(
        [
            *(test_imports or []),
            code,
            "",
            *tests,
            "",
            "print('__ROUTESMITH_PASS__')",
        ]
    )
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "candidate.py"
        script.write_text(program, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(script)],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
    if "__ROUTESMITH_PASS__" in proc.stdout:
        return True, ""
    err = (proc.stderr or "").strip().splitlines()
    return False, err[-1] if err else f"exit {proc.returncode}"


def grade_exec(ex: RoutingExample, response: str) -> tuple[bool | None, dict[str, Any]]:
    code = extract_code(response)
    if code is None:
        return None, {"error": "no code block found"}
    tests = ex.metadata.get("test_list") or []
    if not tests:
        return None, {"error": "no tests in metadata"}
    passed, err = run_python_tests(code, tests, ex.metadata.get("test_imports"))
    return passed, {"error": err} if err else {}


# ---------------------------------------------------------------------- #
GRADERS = {"mcq_letter": grade_mcq, "python_exec": grade_exec}


def grade_example(ex: RoutingExample, which: str) -> tuple[bool | None, dict[str, Any]]:
    """Grade one response. `which` is 'small' or 'large'."""
    grader = GRADERS.get(ex.metadata.get("grader", ""))
    if grader is None:
        return None, {"error": f"no objective grader for {ex.source_benchmark}"}
    response = ex.small_model_response if which == "small" else ex.large_model_response
    return grader(ex, response)


def is_objective(ex: RoutingExample) -> bool:
    return ex.metadata.get("grader") in GRADERS


def grade_all(examples: list[RoutingExample]) -> dict[str, Any]:
    """Grade every objective example in place, writing results into metadata.

    Returns counts including `n_unparseable`, which must be checked: a high
    value means the extraction is failing, and any accuracy read off a run with
    a high unparseable rate is measuring the harness, not the models.
    """
    stats = {
        "n_graded": 0,
        "n_unparseable": {"small": 0, "large": 0},
        "n_correct": {"small": 0, "large": 0},
        "by_benchmark": {},
    }
    for ex in examples:
        if not is_objective(ex):
            continue
        stats["n_graded"] += 1
        bench = stats["by_benchmark"].setdefault(
            ex.source_benchmark,
            {"n": 0, "small_correct": 0, "large_correct": 0, "unparseable": 0},
        )
        bench["n"] += 1
        detail = {}
        for which in ("small", "large"):
            correct, info = grade_example(ex, which)
            detail[which] = {"correct": correct, **info}
            if correct is None:
                stats["n_unparseable"][which] += 1
                bench["unparseable"] += 1
            elif correct:
                stats["n_correct"][which] += 1
                bench[f"{which}_correct"] += 1
        ex.metadata["objective_grade"] = detail
    return stats
