"""Phase 3.3 — the metrics that actually matter.

The router's AUC is not the result. The result is what happens to quality and
cost when the router is deployed. This module computes that, using RouteLLM's
evaluation vocabulary so the numbers sit next to the strongest published
baseline without translation:

    PGR(t)   Performance Gap Recovered at threshold t
             (quality(routed) - quality(all-small)) / (quality(all-large) - quality(all-small))
             0.0 = no better than always-small.  1.0 = matches always-large.

             PGR CAN EXCEED 1.0, and this is not a bug. The frontier model is
             not perfect. On queries where the small model succeeds and the
             large model fails, a router that picks the small model beats the
             always-large baseline. An oracle router on our data reaches
             PGR ~= 1.11 (quality retention ~104%) for exactly this reason.
             This is the mechanism behind Martian's "beats GPT-4 by routing"
             claim; RouteLLM observes the same effect. Do not clamp it -- a
             clamped PGR hides the most interesting operating region, where
             routing improves quality and cost simultaneously.

    APGR     Area under PGR, integrated over the fraction of calls sent to the
             large model. One scalar for a whole cost-quality curve, so routers
             are compared without cherry-picking an operating point.

    CPT(x%)  Call-Performance Threshold: the minimum fraction of calls to the
             large model needed to reach PGR >= x%. Lower is better.

Two additions of our own, both motivated in research/prior_art.md §7:

    failure_rate   Fraction of ALL queries routed small AND unacceptable. This
                   is the number an enterprise buyer asks about, and it is not
                   recoverable from PGR: PGR treats the two error directions
                   symmetrically and this one does not.

    cost_reduction Measured in dollars from real token counts, not inferred
                   from the call split. A 50/50 split does not mean 50% savings
                   when the two models have different output lengths.

Which quality scale
-------------------
Default is **binary acceptability**, for a reason that matters. The dataset
mixes objective outcomes (pass/fail) with judged 1-5 scores; averaging a
projected 5 against a judged 4 would produce a number with no defined units.
Acceptability is uniform across both slices and is exactly the quantity the
router predicts. The 1-5 rubric scale is reported too, restricted to the judged
slice, as a robustness check -- if the two tell different stories, that
disagreement is a finding and belongs in the write-up.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path
from typing import Any, Iterable, Sequence

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

import numpy as np

from data.schema import RoutingExample
from evaluation.cost import estimate_cost

# Thresholds swept to trace the curve. Dense enough that the trapezoidal APGR
# integral is not sensitive to the grid.
DEFAULT_GRID = np.linspace(0.0, 1.0, 201)


# ---------------------------------------------------------------------- #
# extracting the arrays the metrics need
# ---------------------------------------------------------------------- #
def quality_vectors(
    examples: Sequence[RoutingExample], scale: str = "binary"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (q_small, q_large, mask) for the requested scale.

    `mask` marks examples usable on that scale -- the rubric scale excludes the
    objective slice, whose 1/5 values are a storage projection, not a measured
    quality (see evaluation/label.py).
    """
    if scale == "binary":
        q_small, q_large, mask = [], [], []
        for ex in examples:
            small_ok = ex.quality_acceptable
            large_ok = ex.metadata.get("large_acceptable")
            usable = small_ok is not None and large_ok is not None
            mask.append(usable)
            q_small.append(float(bool(small_ok)) if usable else np.nan)
            q_large.append(float(bool(large_ok)) if usable else np.nan)
        return np.array(q_small), np.array(q_large), np.array(mask, dtype=bool)

    if scale == "rubric":
        q_small, q_large, mask = [], [], []
        for ex in examples:
            usable = (
                ex.metadata.get("label_scale") == "rubric_1_5"
                and ex.small_model_quality == ex.small_model_quality
                and ex.large_model_quality == ex.large_model_quality
            )
            mask.append(usable)
            q_small.append(ex.small_model_quality if usable else np.nan)
            q_large.append(ex.large_model_quality if usable else np.nan)
        return np.array(q_small), np.array(q_large), np.array(mask, dtype=bool)

    raise ValueError(f"unknown scale {scale!r}; use 'binary' or 'rubric'")


def cost_vectors(
    examples: Sequence[RoutingExample],
    small_model: str | None = None,
    large_model: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-example USD cost of answering with each model.

    Uses the token counts actually recorded during inference. Falls back to a
    dataset-mean estimate only for examples missing usage data, and how many
    times that happened is reported by `evaluate_router` so a reader can judge
    how much of the cost axis is measured versus imputed.
    """
    small_costs, large_costs = [], []
    for ex in examples:
        inf = ex.metadata.get("inference") or {}
        row = []
        for role, override in (("small", small_model), ("large", large_model)):
            rec = inf.get(role) or {}
            model = override or rec.get("model")
            if model and rec.get("input_tokens") is not None:
                try:
                    row.append(
                        estimate_cost(model, rec["input_tokens"], rec.get("output_tokens", 0))
                    )
                    continue
                except KeyError:
                    pass
            row.append(np.nan)
        small_costs.append(row[0])
        large_costs.append(row[1])

    sc, lc = np.array(small_costs), np.array(large_costs)
    for arr in (sc, lc):
        missing = np.isnan(arr)
        if missing.any() and (~missing).any():
            arr[missing] = np.nanmean(arr)
    return sc, lc


# ---------------------------------------------------------------------- #
# the sweep
# ---------------------------------------------------------------------- #
def sweep(
    scores: np.ndarray,
    q_small: np.ndarray,
    q_large: np.ndarray,
    cost_small: np.ndarray,
    cost_large: np.ndarray,
    acceptable: np.ndarray,
    grid: np.ndarray = DEFAULT_GRID,
) -> dict[str, np.ndarray]:
    """Sweep the decision threshold and compute the operating point at each.

    `scores` is P(small model is acceptable). Route small when score >= t, so
    t = 0 sends everything to the small model and t > 1 sends everything to the
    large one.
    """
    n = len(scores)
    q_all_small = float(q_small.mean())
    q_all_large = float(q_large.mean())
    gap = q_all_large - q_all_small

    cost_all_large = float(cost_large.sum())
    cost_all_small = float(cost_small.sum())

    out = {k: [] for k in (
        "threshold", "frac_small", "frac_large", "quality", "quality_retention",
        "pgr", "cost", "cost_reduction", "failure_rate", "unnecessary_large_rate",
        "n_small", "n_failures",
    )}

    for t in grid:
        route_small = scores >= t
        q = np.where(route_small, q_small, q_large)
        c = np.where(route_small, cost_small, cost_large)
        n_small = int(route_small.sum())

        # Routed small AND the small model was not acceptable: quality actually
        # lost. Denominator is ALL queries, not just those routed small -- the
        # buyer's question is "what share of my traffic gets a bad answer".
        failures = int((route_small & ~acceptable).sum())
        # The money-wasted direction: sent to the large model when the small one
        # would have been fine.
        wasted = int(((~route_small) & acceptable).sum())

        q_mean = float(q.mean())
        out["threshold"].append(float(t))
        out["frac_small"].append(n_small / n)
        out["frac_large"].append(1 - n_small / n)
        out["quality"].append(q_mean)
        out["quality_retention"].append(q_mean / q_all_large if q_all_large else np.nan)
        out["pgr"].append((q_mean - q_all_small) / gap if gap else np.nan)
        out["cost"].append(float(c.sum()))
        out["cost_reduction"].append(
            1 - float(c.sum()) / cost_all_large if cost_all_large else np.nan
        )
        out["failure_rate"].append(failures / n)
        out["unnecessary_large_rate"].append(wasted / n)
        out["n_small"].append(n_small)
        out["n_failures"].append(failures)

    curve = {k: np.asarray(v) for k, v in out.items()}
    curve["_baselines"] = {
        "quality_all_small": q_all_small,
        "quality_all_large": q_all_large,
        "gap": gap,
        "cost_all_small": cost_all_small,
        "cost_all_large": cost_all_large,
        "n": n,
    }
    return curve


def apgr(curve: dict[str, np.ndarray]) -> float:
    """Average PGR — the area under PGR as a function of calls to the large model.

    Integrated over `frac_large` rather than over the threshold, because the
    threshold has no meaning across routers (one model's 0.5 is another's 0.8)
    while the fraction of expensive calls is the shared cost axis. This is the
    right way to compare routers, and it is what RouteLLM reports.
    """
    x, y = curve["frac_large"], curve["pgr"]
    order = np.argsort(x)
    x, y = x[order], y[order]
    keep = ~np.isnan(y)
    x, y = x[keep], y[keep]
    if len(x) < 2:
        return float("nan")
    # Anchor the endpoints: 0% large calls recovers 0 of the gap by definition,
    # 100% recovers all of it. Without anchoring, a router whose scores never
    # reach the extremes gets an APGR computed over a shorter interval and looks
    # artificially good.
    if x[0] > 0:
        x, y = np.r_[0.0, x], np.r_[0.0, y]
    if x[-1] < 1:
        x, y = np.r_[x, 1.0], np.r_[y, 1.0]
    return float(np.trapezoid(y, x))


def cpt(curve: dict[str, np.ndarray], target_pgr: float = 0.5) -> float:
    """CPT(x%) — minimum fraction of calls to the large model reaching PGR >= x.

    Returns NaN when the router never reaches the target, which is itself a
    result and must not be silently reported as 1.0.
    """
    hit = curve["pgr"] >= target_pgr
    if not hit.any():
        return float("nan")
    return float(curve["frac_large"][hit].min())


def operating_point(curve: dict[str, np.ndarray], idx: int) -> dict[str, float]:
    return {
        k: float(v[idx])
        for k, v in curve.items()
        if isinstance(v, np.ndarray) and v.ndim == 1
    }


def recommend_operating_point(
    curve: dict[str, np.ndarray],
    min_quality_retention: float = 0.95,
) -> dict[str, Any]:
    """Pick a deployable threshold under an explicit quality floor.

    The floor is a stated policy, not a discovered optimum: "retain at least
    X% of frontier quality, then save as much as possible". Choosing the point
    that maximizes some blended score would be picking the objective after
    seeing the data.
    """
    ok = curve["quality_retention"] >= min_quality_retention
    if not ok.any():
        return {
            "found": False,
            "reason": (
                f"No threshold retains >= {min_quality_retention:.0%} of the large "
                "model's quality. Either the small model is too weak for this "
                "constraint or the router carries too little signal."
            ),
        }
    # Among qualifying points, the cheapest.
    idx = int(np.argmax(np.where(ok, curve["cost_reduction"], -np.inf)))
    point = operating_point(curve, idx)
    return {
        "found": True,
        "constraint": f"quality_retention >= {min_quality_retention:.0%}",
        **point,
        "statement": (
            f"At threshold {point['threshold']:.3f}, the router sends "
            f"{point['frac_small']:.1%} of queries to the small model, retaining "
            f"{point['quality_retention']:.1%} of the large model's quality "
            f"(PGR {point['pgr']:.3f}) while reducing cost by "
            f"{point['cost_reduction']:.1%}. "
            f"{point['failure_rate']:.1%} of all queries are answered by the small "
            "model unacceptably."
        ),
    }


# ---------------------------------------------------------------------- #
def evaluate_router(
    name: str,
    scores: np.ndarray,
    examples: Sequence[RoutingExample],
    scale: str = "binary",
    grid: np.ndarray = DEFAULT_GRID,
    quality_floor: float = 0.95,
) -> dict[str, Any]:
    """Full system-level evaluation of one router on one test set."""
    q_small, q_large, mask = quality_vectors(examples, scale=scale)
    if mask.sum() == 0:
        return {"router": name, "scale": scale, "error": "no usable examples on this scale"}

    kept = [ex for ex, m in zip(examples, mask) if m]
    cost_small, cost_large = cost_vectors(kept)
    n_imputed = int(
        sum(1 for ex in kept if not (ex.metadata.get("inference") or {}).get("small", {}).get("input_tokens"))
    )

    s = scores[mask]
    qs, ql = q_small[mask], q_large[mask]
    acceptable = np.array([bool(ex.quality_acceptable) for ex in kept])

    curve = sweep(s, qs, ql, cost_small, cost_large, acceptable, grid=grid)
    base = curve["_baselines"]

    return {
        "router": name,
        "scale": scale,
        "n_test": int(mask.sum()),
        "n_excluded_by_scale": int((~mask).sum()),
        "n_cost_imputed": n_imputed,
        "baselines": base,
        "apgr": apgr(curve),
        "cpt": {
            "cpt_50": cpt(curve, 0.50),
            "cpt_80": cpt(curve, 0.80),
            "cpt_90": cpt(curve, 0.90),
            "cpt_95": cpt(curve, 0.95),
        },
        "recommended": recommend_operating_point(curve, quality_floor),
        "curve": {k: v.tolist() for k, v in curve.items() if isinstance(v, np.ndarray)},
    }


# ---------------------------------------------------------------------- #
def router_overhead(
    queries: list[str], include_embedding: bool = True, n: int = 100
) -> dict[str, Any]:
    """Spec 5.1 item 7 — router latency, and the argument for interpretability.

    Both routers are timed one query at a time, because that is how a deployed
    router runs. If interpretable-feature extraction is ~1ms and embedding is
    ~20ms, the interpretable router is not merely explainable but materially
    cheaper to run — and the >100ms figure the spec flags as a problem is a
    threshold neither should approach.
    """
    import time

    from features.extract import FeatureExtractor

    fx = FeatureExtractor()
    fx.extract("warmup")  # exclude lazy tokenizer load

    lat = []
    for q in queries[:n]:
        t = time.perf_counter()
        fx.extract(q)
        lat.append((time.perf_counter() - t) * 1000)
    arr = np.asarray(lat)
    out: dict[str, Any] = {
        "interpretable_features": {
            "n": len(arr),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
            "mean_ms": float(arr.mean()),
        }
    }
    if include_embedding:
        from features.embed import time_embedding_latency

        out["embedding"] = time_embedding_latency(queries, n=n)
    out["budget_ms"] = 100.0
    out["note"] = (
        "Prediction time for a fitted LogisticRegression / GBT on <=70 features is "
        "well under 1ms and is dominated by feature extraction; the numbers above "
        "are the router's real cost. Compare against the model call being avoided, "
        "which is hundreds to thousands of milliseconds."
    )
    return out
