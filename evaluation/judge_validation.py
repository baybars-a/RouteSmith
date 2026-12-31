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
import math
import sys as _sys
from pathlib import Path
from typing import Any

import numpy as np

# Runnable as `python evaluation/judge_validation.py` (the path the project spec
# names) as well as importable as `evaluation.judge_validation`.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

from data.schema import RoutingExample, read_jsonl  # noqa: E402
from evaluation.label import ACCEPTABLE_THRESHOLD  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KAPPA_BAR = 0.6
MIN_PAIRS = 200


def passes(n, kappa) -> bool:
    return (type(n) is int and n >= MIN_PAIRS and type(kappa) in (int, float)
            and math.isfinite(kappa) and KAPPA_BAR <= kappa <= 1)


def validated(report) -> bool:
    """Legacy reports did not check distinct IDs or retain unrounded kappa."""
    return (isinstance(report, dict) and report.get("min_distinct_pairs") == MIN_PAIRS
            and report.get("meets_bar") is True
            and passes(report.get("n"), report.get("cohens_kappa_binary")))


def _score(record):
    value = record.get("score") if isinstance(record, dict) else None
    return int(value) if type(value) in (int, float) and value in range(1, 6) else None


def _small(metadata, field):
    section = metadata.get(field)
    entry = section.get("small") if isinstance(section, dict) else None
    return entry if isinstance(entry, dict) else {}


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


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
    if k == 2 and weights is None:
        # Keep counts exact until the final division, including at the gate.
        tn, fp, fn, tp = map(int, obs.ravel())
        expected = (tn + fp) * (fp + tp) + (fn + tp) * (tn + fn)
        return 1 - len(a) * (fp + fn) / expected if expected else float("nan")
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
    pairs = {}
    for ex in examples:
        if not isinstance(ex.query_id, str) or not ex.query_id.strip() or not isinstance(ex.metadata, dict):
            continue
        h = _score(ex.metadata.get("human_label"))
        j = _small(ex.metadata, "judge")
        if h is not None and j.get("ok") is True and _score(j) is not None:
            pairs.setdefault(ex.query_id.strip(), set()).add((h, _score(j)))
    unique = [next(iter(v)) for v in pairs.values() if len(v) == 1]
    human, judge = map(list, zip(*unique)) if unique else ([], [])
    n = len(human)
    gate = {"n": n, "min_distinct_pairs": MIN_PAIRS, "kappa_bar": KAPPA_BAR,
            "conflicting_ids": len(pairs) - n}
    if n == 0:
        note = "FAIL. No valid distinct overlapping ratings. Run scripts/human_label.py."
        return {**gate, "meets_bar": False, "cohens_kappa_binary": None,
                "note": note, "interpretation": note}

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
        **gate,
        "meets_bar": passes(n, k_bin),
        "cohens_kappa_binary": k_bin if math.isfinite(k_bin) else None,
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
    return _json_safe(result)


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
    decision = "PASS" if validated(r) else "FAIL"
    value = "undefined" if k is None else str(k)
    verdict = (f"{decision}. Found {r['n']} valid distinct pairs and binary kappa {value}. "
               f"Requires at least {MIN_PAIRS} pairs and finite binary kappa >= {KAPPA_BAR}.")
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
        if not isinstance(ex.metadata, dict):
            continue
        obj = _small(ex.metadata, "objective_grade")
        j = _small(ex.metadata, "judge")
        if obj.get("correct") is not None and j.get("ok") is True and _score(j) is not None:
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
        "Objective agreement is a separate diagnostic. Only the human overlap "
        "and binary kappa determine the gate for judged results."
    )
    return out


# ---------------------------------------------------------------------- #
def run(path: Path, out: Path | None) -> dict[str, Any]:
    examples = read_jsonl(path) if path.is_file() else []
    report = {
        "source": str(path),
        "n_examples": len(examples),
        "acceptable_threshold": ACCEPTABLE_THRESHOLD,
        "judge_vs_human": judge_vs_human(examples),
        "judge_vs_objective": judge_vs_objective(examples),
    }
    report = _json_safe(report)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labeled", default=str(ROOT / "data" / "labeled.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results" / "judge_validation.json"))
    args = ap.parse_args()

    report = run(Path(args.labeled), Path(args.out))
    print(json.dumps(report, indent=2))

    jh = report["judge_vs_human"]
    if not validated(jh):
        raise SystemExit(jh["interpretation"])
    print(jh["interpretation"])


if __name__ == "__main__":
    main()
