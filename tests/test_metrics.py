"""Correctness tests for the statistics this project reports as results.

    python -m pytest tests/ -v          (or: python tests/test_metrics.py)

Scope is deliberately narrow. These are not tests of the pipeline -- that is
`scripts/smoke_test.py`, which runs every stage end to end. These are tests of
the four numbers that appear in `results/summary.md` as headline claims, where a
silent implementation error would not crash anything and would simply produce a
wrong published result:

  1. Cohen's kappa            -- the judge-validation gate (bar: kappa >= 0.6)
  2. Spearman's rho           -- reported alongside it
  3. APGR / PGR               -- the router comparison metric
  4. Router feature latency   -- reported against a 100ms budget

kappa and rho are implemented by hand in `evaluation/judge_validation.py` rather
than imported, so that a reader can see the definition being used without
trusting a dependency. That choice is only defensible if the hand-rolled
version is checked against the reference implementation, which is what the first
two tests do.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pytest
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

from evaluation.judge_validation import bootstrap_ci, cohens_kappa, spearman_rho
from evaluation.system_metrics import apgr, cpt, sweep
from features.extract import FeatureExtractor

RNG = np.random.default_rng(0)


# ---------------------------------------------------------------------- #
# 1. Cohen's kappa vs. sklearn
# ---------------------------------------------------------------------- #
@pytest.mark.parametrize("weights", [None, "linear", "quadratic"])
def test_kappa_matches_sklearn_on_rating_scale(weights):
    """Hand-rolled kappa must equal sklearn's on 1-5 rating data."""
    human = [5, 4, 3, 2, 1, 3, 4, 5, 2, 1, 3, 3, 4, 2, 5, 1, 4, 3]
    judge = [4, 4, 3, 3, 1, 2, 5, 5, 2, 2, 3, 4, 4, 1, 5, 2, 3, 3]
    assert cohens_kappa(human, judge, weights=weights) == pytest.approx(
        cohen_kappa_score(human, judge, weights=weights), abs=1e-9
    )


def test_kappa_matches_sklearn_on_binary_decision():
    """The binary accept/reject kappa is the one the go/no-go bar is set on."""
    for _ in range(20):
        a = RNG.integers(0, 2, 120).tolist()
        b = [x if RNG.random() < 0.75 else 1 - x for x in a]  # correlated, not identical
        assert cohens_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b), abs=1e-9)


def test_kappa_bounds():
    """Perfect agreement is 1.0; independent raters sit near 0."""
    a = RNG.integers(0, 2, 200).tolist()
    assert cohens_kappa(a, a) == pytest.approx(1.0)
    independent = [
        cohens_kappa(RNG.integers(0, 2, 400).tolist(), RNG.integers(0, 2, 400).tolist())
        for _ in range(30)
    ]
    assert abs(float(np.mean(independent))) < 0.05


# ---------------------------------------------------------------------- #
# 2. Spearman's rho vs. scipy
# ---------------------------------------------------------------------- #
def test_spearman_matches_scipy_with_ties():
    """Ties are the common case on a 1-5 scale; average ranks must be used.

    A tie-naive implementation inflates rho, which would overstate agreement
    between the judge and the human labeller in exactly the direction that
    flatters the project.
    """
    human = [5.0, 4, 3, 2, 1, 3, 4, 5, 2, 1, 3, 3, 4, 2, 5, 1, 4, 3]
    judge = [4.0, 4, 3, 3, 1, 2, 5, 5, 2, 2, 3, 4, 4, 1, 5, 2, 3, 3]
    assert spearman_rho(human, judge) == pytest.approx(
        spearmanr(human, judge).statistic, abs=1e-9
    )


def test_spearman_matches_scipy_on_random_data():
    for _ in range(20):
        a = RNG.integers(1, 6, 60).astype(float).tolist()
        b = RNG.integers(1, 6, 60).astype(float).tolist()
        expected = spearmanr(a, b).statistic
        got = spearman_rho(a, b)
        if expected != expected:  # scipy returned NaN on a degenerate draw
            assert got != got
        else:
            assert got == pytest.approx(expected, abs=1e-9)


def test_bootstrap_ci_brackets_the_point_estimate():
    a = RNG.integers(0, 2, 150).tolist()
    b = [x if RNG.random() < 0.8 else 1 - x for x in a]
    lo, hi = bootstrap_ci(cohens_kappa, a, b, n_boot=400, seed=1)
    assert lo <= cohens_kappa(a, b) <= hi


# ---------------------------------------------------------------------- #
# 3. PGR / APGR
# ---------------------------------------------------------------------- #
def _toy_sweep(scores, q_small, q_large, acceptable, cost_small=None, cost_large=None):
    n = len(scores)
    return sweep(
        np.asarray(scores, dtype=float),
        np.asarray(q_small, dtype=float),
        np.asarray(q_large, dtype=float),
        np.full(n, 0.001) if cost_small is None else np.asarray(cost_small, dtype=float),
        np.full(n, 0.100) if cost_large is None else np.asarray(cost_large, dtype=float),
        np.asarray(acceptable, dtype=bool),
    )


def test_pgr_endpoints_are_anchored():
    """Routing everything small recovers none of the gap; everything large, all of it."""
    q_small = [1, 0, 1, 0, 1, 0, 0, 0]
    q_large = [1, 1, 1, 1, 1, 1, 1, 0]
    curve = _toy_sweep([0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.15, 0.05], q_small, q_large, q_small)
    assert curve["pgr"][0] == pytest.approx(0.0, abs=1e-9)      # t=0 -> all small
    assert curve["frac_small"][0] == pytest.approx(1.0)
    assert curve["frac_small"][-1] == pytest.approx(0.0)         # t=1 -> all large
    assert curve["pgr"][-1] == pytest.approx(1.0, abs=1e-9)


def test_pgr_exceeds_one_when_the_large_model_is_imperfect():
    """The property the README calls out: routing can beat always-large.

    Query 4 is one the small model gets right and the large model gets wrong.
    A router that picks the small model there outscores the always-large
    baseline, so PGR > 1. Clamping this would hide the region of the Pareto
    curve where quality and cost improve together.
    """
    q_small = [1, 0, 1, 0, 1]
    q_large = [1, 1, 1, 1, 0]  # large fails on the last one, small succeeds
    curve = _toy_sweep([1.0, 0.0, 1.0, 0.0, 1.0], q_small, q_large, q_small)
    assert max(curve["pgr"]) > 1.0
    assert min(curve["pgr"]) >= -1e-9


def test_apgr_of_a_perfect_router_beats_a_random_one():
    n = 200
    acceptable = RNG.random(n) < 0.6
    q_small = acceptable.astype(float)
    q_large = (RNG.random(n) < 0.95).astype(float)
    perfect = _toy_sweep(acceptable.astype(float), q_small, q_large, acceptable)
    random_ = _toy_sweep(RNG.random(n), q_small, q_large, acceptable)
    assert apgr(perfect) > apgr(random_)
    assert 0.3 < apgr(random_) < 0.7  # an uninformative router integrates to ~0.5


def test_cpt_is_nan_when_the_target_is_never_reached():
    """A router that never reaches the target must report NaN, not 1.0.

    Silently returning 1.0 would read as "needs all the calls" rather than
    "never gets there", and the two are different results.
    """
    q_small = [0, 0, 0, 0]
    q_large = [1, 1, 1, 1]
    curve = _toy_sweep([0.5, 0.5, 0.5, 0.5], q_small, q_large, [False] * 4)
    assert np.isnan(cpt(curve, target_pgr=2.0))
    assert not np.isnan(cpt(curve, target_pgr=0.5))


def test_failure_rate_counts_all_queries_not_just_routed_ones():
    """Denominator check. The buyer's question is 'what share of MY traffic
    gets a bad answer', not 'what share of the cheap calls went wrong'."""
    acceptable = [True, False, True, False]
    curve = _toy_sweep([1.0, 1.0, 0.0, 0.0], [1, 0, 1, 0], [1, 1, 1, 1], acceptable)
    # At t=0.5 the first two are routed small; exactly one of them is bad.
    idx = int(np.argmin(np.abs(np.asarray(curve["threshold"]) - 0.5)))
    assert curve["failure_rate"][idx] == pytest.approx(0.25)  # 1 of 4, not 1 of 2


# ---------------------------------------------------------------------- #
# 4. Router latency against the stated budget
# ---------------------------------------------------------------------- #
def test_feature_extraction_stays_inside_the_router_budget():
    """The interpretability argument depends on the router being cheap.

    Budget is 100ms (project spec 5.1 item 7). The assertion is set at 25ms
    p99 -- comfortably above the ~3ms measured on a normal machine, but far
    enough below the budget that a regression like the per-word tokenizer
    call this replaced (which cost ~160ms/query) fails the test rather than
    quietly eroding the headline claim.
    """
    queries = [
        "What is 2+2?",
        "Write a Python function that merges two sorted lists and returns the result.",
        "Act as a tax attorney. Given a Delaware C-corp with revenue over $10M, "
        "explain Section 174 amortization step by step. Return JSON, under 200 words.",
        "Compose an engaging travel blog post about Hawaii, highlighting cultural "
        "experiences and must-see attractions. " * 12,
    ]
    fx = FeatureExtractor()
    fx.extract("warmup")  # exclude one-time tokenizer construction

    lat = []
    for _ in range(25):
        for q in queries:
            t = time.perf_counter()
            fx.extract(q)
            lat.append((time.perf_counter() - t) * 1000)

    p99 = float(np.percentile(lat, 99))
    assert p99 < 25.0, f"feature extraction p99 = {p99:.1f}ms (budget 100ms, guard 25ms)"


def test_feature_vector_is_finite_and_stable():
    """NaN or inf in a feature silently poisons every downstream model."""
    fx = FeatureExtractor()
    for q in ["", "   ", "?", "a" * 5000, "Ünïcödé — em-dash, 日本語, emoji 🎯"]:
        vec = fx.extract(q)
        assert vec, f"no features produced for {q[:20]!r}"
        assert all(np.isfinite(v) for v in vec.values()), f"non-finite feature for {q[:20]!r}"
    # Same input, same output — a router whose features drift is untrainable.
    assert fx.extract(queries := "List three uses for a paperclip.") == fx.extract(queries)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
