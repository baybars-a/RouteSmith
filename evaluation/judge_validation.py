"""Is the LLM judge trustworthy? Measure it; don't assume it.

    python evaluation/judge_validation.py

Every published router in research/prior_art.md trains on labels whose quality
is never measured: RouteLLM uses Arena preferences, Hybrid LLM uses BART Score,
FrugalGPT uses task accuracy, AutoMix uses self-verification. None report an
agreement statistic for the label they actually train on. Since no router can
be more reliable than its labels, that is an unbounded error term sitting under
every published number.

This module reports two independent checks, and the second is the stronger one:

**A. Judge vs. human (Tier 3 vs. Tier 2).**
Cohen's kappa (quadratic-weighted and unweighted) and Spearman's rho on the
>= 200 examples with both. Pre-registered bar: **kappa >= 0.6**. Below that the
judge is not reliable enough and the judge prompt gets revised -- not the bar.

**B. Judge vs. execution / exact match (Tier 3 vs. Tier 1).**
Where the judge scored an example that also has an objective grade, we can
check the judge against *ground truth* rather than against another opinion.
This is free (the objective slice is already judged) and is stronger evidence
than human agreement, because a human and an LLM judge can be wrong together.
Reported as accuracy, and as the false-accept / false-reject split -- the
direction of the judge's error propagates directly into the router's error.

Chance-corrected agreement is used deliberately. Raw agreement on a dataset that
is ~65% acceptable can look like 0.8 while carrying almost no information.
"""

from __future__ import annotations

import argparse
import json
import sys as _sys
from pathlib import Path
from typing import Any

# Runnable as `python evaluation/judge_validation.py` (the path the project spec
# names) as well as importable as `evaluation.judge_validation`.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

import numpy as np

from data.schema import RoutingExample, read_jsonl
from evaluation.label import ACCEPTABLE_THRESHOLD

ROOT = Path(__file__).resolve().parents[1]
KAPPA_BAR = 0.6


# ---------------------------------------------------------------------- #
# agreement statistics
# ---------------------------------------------------------------------- #
def cohens_kappa(a: list[int], b: list[int], weights: str | None = None) -> float:
    """Cohen's kappa. `weights` in {None, 'linear', 'quadratic'}.

    Implemented here rather than pulled from sklearn so the definition used is
    visible in the repo -- this number is a headline result and a reader should
    not have to trust an import to know what was computed.
    """
    labels = sorted(set(a) | set(b))
    idx = {v: i for i, v in enumerate(labels)}
    k = len(labels)
    if k < 2:
        return float("nan")

    obs = np.zeros((k, k), dtype=float)
    for x, y in zip(a, b):
        obs[idx[x], idx[y]] += 1
    n = obs.sum()
    obs /= n

    row = obs.sum(axis=1)
    col = obs.sum(axis=0)
    exp = np.outer(row, col)

    if weights is None:
        w = 1.0 - np.eye(k)
    else:
        i, j = np.indices((k, k))
        d = np.abs(np.array(labels)[i] - np.array(labels)[j]).astype(float)
        d = d if weights == "linear" else d**2
        w = d / d.max() if d.max() else d

    denom = (w * exp).sum()
    return float("nan") if denom == 0 else float(1 - (w * obs).sum() / denom)


def spearman_rho(a: list[float], b: list[float]) -> float:
    """Spearman's rho with average ranks for ties (ties are the common case on
    a 1-5 scale, and ignoring them inflates the correlation)."""
    if len(a) < 3:
        return float("nan")

    def rank(x: list[float]) -> np.ndarray:
        arr = np.asarray(x, dtype=float)
        order = arr.argsort()
        ranks = np.empty(len(arr), dtype=float)
        ranks[order] = np.arange(1, len(arr) + 1, dtype=float)
        for v in np.unique(arr):
            mask = arr == v
            if mask.sum() > 1:
                ranks[mask] = ranks[mask].mean()
        return ranks

    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def bootstrap_ci(
    fn, a: list, b: list, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile bootstrap CI. A kappa of 0.62 on 200 examples has a wide
    interval, and reporting the point estimate alone against a 0.6 bar would
    overstate how settled the answer is."""
    rng = np.random.default_rng(seed)
    n = len(a)
    if n < 5:
        return (float("nan"), float("nan"))
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            v = fn([a[i] for i in idx], [b[i] for i in idx])
        except Exception:  # noqa: BLE001 — degenerate resample; skip it
            continue
        if v == v:  # not NaN
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


# ---------------------------------------------------------------------- #
# A. judge vs human
# ---------------------------------------------------------------------- #
def judge_vs_human(examples: list[RoutingExample]) -> dict[str, Any]:
    human, judge = [], []
    for ex in examples:
        h = (ex.metadata.get("human_label") or {}).get("score")
        j = (ex.metadata.get("judge") or {}).get("small", {})
        if h is not None and j.get("ok"):
            human.append(int(h))
            judge.append(int(j["score"]))

    n = len(human)
    if n == 0:
        return {"n": 0, "note": "No overlapping human+judge labels. Run scripts/human_label.py."}

    h_bin = [int(s >= ACCEPTABLE_THRESHOLD) for s in human]
    j_bin = [int(s >= ACCEPTABLE_THRESHOLD) for s in judge]

    k_bin = cohens_kappa(h_bin, j_bin)
    k_quad = cohens_kappa(human, judge, weights="quadratic")
    rho = spearman_rho([float(x) for x in human], [float(x) for x in judge])

    # Confusion on the binary decision that actually matters.
    tp = sum(1 for a, b in zip(h_bin, j_bin) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(h_bin, j_bin) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(h_bin, j_bin) if a == 0 and b == 1)  # judge too lenient
    fn = sum(1 for a, b in zip(h_bin, j_bin) if a == 1 and b == 0)  # judge too strict

    result = {
        "n": n,
        "meets_bar": bool(k_bin >= KAPPA_BAR),
        "kappa_bar": KAPPA_BAR,
        "cohens_kappa_binary": round(k_bin, 4),
        "cohens_kappa_binary_ci95": [round(v, 4) for v in bootstrap_ci(cohens_kappa, h_bin, j_bin)],
        "cohens_kappa_quadratic_1to5": round(k_quad, 4),
        "spearman_rho_1to5": round(rho, 4),
        "spearman_rho_ci95": [
            round(v, 4)
            for v in bootstrap_ci(spearman_rho, [float(x) for x in human], [float(x) for x in judge])
        ],
        "exact_agreement_1to5": round(
            sum(1 for a, b in zip(human, judge) if a == b) / n, 4
        ),
        "within_one_point": round(
            sum(1 for a, b in zip(human, judge) if abs(a - b) <= 1) / n, 4
        ),
        "mean_judge_minus_human": round(float(np.mean(judge) - np.mean(human)), 4),
        "binary_confusion": {
            "both_acceptable": tp,
            "both_unacceptable": tn,
            "judge_lenient": fp,
            "judge_strict": fn,
        },
    }
    result["interpretation"] = _interpret(result)
    return result


def _interpret(r: dict[str, Any]) -> str:
    k = r["cohens_kappa_binary"]
    bias = r["mean_judge_minus_human"]
    direction = (
        "systematically more lenient than the human"
        if bias > 0.25
        else "systematically stricter than the human"
        if bias < -0.25
        else "not systematically biased relative to the human"
    )
    verdict = (
        f"kappa = {k:.3f} >= {KAPPA_BAR}: the judge is reliable enough to label the "
        "open-ended slice."
        if k >= KAPPA_BAR
        else f"kappa = {k:.3f} < {KAPPA_BAR}: the judge is NOT reliable enough. Revise the "
        "judge prompt in evaluation/judge.py and re-run. Do not lower the bar."
    )
    lean = (
        " A lenient judge inflates the measured acceptability rate, which makes the "
        "routing problem look easier than it is."
        if bias > 0.25
        else " A strict judge deflates the acceptability rate and biases the router "
        "toward the expensive model."
        if bias < -0.25
        else ""
    )
    return f"{verdict} On the 1-5 scale the judge is {direction} (mean delta {bias:+.2f}).{lean}"


# ---------------------------------------------------------------------- #
# B. judge vs objective ground truth
# ---------------------------------------------------------------------- #
def judge_vs_objective(examples: list[RoutingExample]) -> dict[str, Any]:
    """The stronger check: the judge against execution results and exact match.

    A human and an LLM judge can be wrong in the same direction. MBPP's asserts
    cannot.
    """
    rows = []
    for ex in examples:
        obj = (ex.metadata.get("objective_grade") or {}).get("small", {})
        j = (ex.metadata.get("judge") or {}).get("small", {})
        if obj.get("correct") is not None and j.get("ok"):
            rows.append((ex.source_benchmark, bool(obj["correct"]), int(j["score"])))

    if not rows:
        return {"n": 0, "note": "No examples with both an objective grade and a judge score."}

    out: dict[str, Any] = {"n": len(rows), "by_benchmark": {}}
    for bench in sorted({r[0] for r in rows}):
        sub = [(c, s) for b, c, s in rows if b == bench]
        truth = [int(c) for c, _ in sub]
        pred = [int(s >= ACCEPTABLE_THRESHOLD) for _, s in sub]
        n = len(sub)
        agree = sum(1 for a, b in zip(truth, pred) if a == b)
        # Judge says acceptable, ground truth says wrong. The dangerous
        # direction: these become mislabeled "route small is fine" examples.
        false_accept = sum(1 for a, b in zip(truth, pred) if a == 0 and b == 1)
        false_reject = sum(1 for a, b in zip(truth, pred) if a == 1 and b == 0)
        out["by_benchmark"][bench] = {
            "n": n,
            "agreement": round(agree / n, 4),
            "cohens_kappa": round(cohens_kappa(truth, pred), 4),
            "judge_false_accept": false_accept,
            "judge_false_accept_rate": round(false_accept / n, 4),
            "judge_false_reject": false_reject,
            "judge_false_reject_rate": round(false_reject / n, 4),
            "mean_judge_score_when_correct": round(
                float(np.mean([s for c, s in sub if c])) if any(c for c, _ in sub) else float("nan"), 3
            ),
            "mean_judge_score_when_wrong": round(
                float(np.mean([s for c, s in sub if not c])) if any(not c for c, _ in sub) else float("nan"), 3
            ),
        }

    truth = [int(c) for _, c, _ in rows]
    pred = [int(s >= ACCEPTABLE_THRESHOLD) for _, _, s in rows]
    out["overall"] = {
        "agreement": round(sum(1 for a, b in zip(truth, pred) if a == b) / len(rows), 4),
        "cohens_kappa": round(cohens_kappa(truth, pred), 4),
        "cohens_kappa_ci95": [round(v, 4) for v in bootstrap_ci(cohens_kappa, truth, pred)],
    }
    out["interpretation"] = (
        "This compares the judge against ground truth rather than against another "
        "opinion. A judge that separates correct from incorrect answers here is "
        "trustworthy on the open-ended slice for the same reason; a judge that does "
        "not is not, regardless of how well it agrees with a human. Report the "
        "false-accept rate specifically: it is the rate at which the label itself "
        "tells the router to trust the small model when it should not."
    )
    return out


# ---------------------------------------------------------------------- #
def run(path: Path, out: Path | None) -> dict[str, Any]:
    examples = read_jsonl(path)
    report = {
        "source": str(path),
        "n_examples": len(examples),
        "acceptable_threshold": ACCEPTABLE_THRESHOLD,
        "judge_vs_human": judge_vs_human(examples),
        "judge_vs_objective": judge_vs_objective(examples),
    }
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labeled", default=str(ROOT / "data" / "labeled.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results" / "judge_validation.json"))
    args = ap.parse_args()

    report = run(Path(args.labeled), Path(args.out))
    print(json.dumps(report, indent=2))

    jh = report["judge_vs_human"]
    if jh.get("n", 0) == 0:
        print("\nNO HUMAN LABELS YET -- run scripts/human_label.py (>= 200 examples).")
        print("The project spec requires this validation; it cannot be skipped.")
    elif not jh["meets_bar"]:
        raise SystemExit(
            f"\nFAIL: kappa {jh['cohens_kappa_binary']} < {KAPPA_BAR}. "
            "Revise the judge prompt and re-run before using judge labels."
        )
    else:
        print(f"\nPASS: kappa {jh['cohens_kappa_binary']} >= {KAPPA_BAR}.")


if __name__ == "__main__":
    main()
