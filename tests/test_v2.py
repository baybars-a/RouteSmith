import numpy as np
import pandas as pd
import pytest

from data.xroutebench import config
from evaluation.budget_evaluation import Rule
from evaluation.cost_model import budgets, cost
from v2.experiment import run_fold
from evaluation.xroute_experiment import Fold
from v2.panel import join_status, status
from v2.policy import ONE, Plan, fit, fixed, fraction, predictions, tune
from v2.replay import Outcomes, paths
from v2.report import decision_table, seeded, segment


def test_hand_graded_paths():
    # Both, neither, cheap only, premium only on ordinary text, two blank cases,
    # missing response, and an unselected blank premium response.
    text = ["yes", "no", "only", "wrong", "  \t\n", "", None, "answer"]
    y = np.array([[1, 1], [0, 0], [1, 0], [0, 1], [0, 1], [0, 0], [0, 1], [1, 0]])
    blank = np.column_stack([[status(v) == "blank" for v in text], np.arange(8) == 7])
    bill = np.tile([0.001, 0.004], (8, 1))
    time = np.tile([2.0, 5.0], (8, 1))
    obs = Outcomes(y, bill, time, blank)
    plan = Plan("", fixed(0), 1)
    prob = paths(plan, {}, blank)
    np.testing.assert_array_equal(prob[:, 2], [0, 0, 0, 0, 1, 1, 0, 0])
    np.testing.assert_array_equal(obs.values(prob)[:, 0], [1, 0, 1, 0, 1, 0, 0, 1])
    m = obs.summary(prob)
    assert m["quality"] == 0.5 and m["usd_1k"] == 2 and m["mean_s"] == 3.25
    assert (m["p50_s"], m["p95_s"], m["calls_1k"]) == (2, 7, 1250)
    assert m["residual_blanks"] == 0 and m["recovered"] == 1
    half = Plan("", fixed(0), 0.5)
    p = paths(half, {}, blank)
    assert obs.summary(p)["usd_1k"] == 1.5
    assert obs.summary(p)["residual_blanks"] == 1
    np.testing.assert_array_equal(seeded(p, 17), paths(half, {}, blank, 17))
    # On escalation, always take the second grade, even if the first had credit.
    y[4] = [1, 0]
    assert Outcomes(y, bill, time, blank).values(prob)[4, 0] == 0


def test_status_and_integrity():
    assert [status(v) for v in [None, np.nan, pd.NA, 4, {}, b"", "\x00", "\t", "wrong"]] == [
        "missing",
        "missing",
        "missing",
        "non_string",
        "non_string",
        "non_string",
        "malformed",
        "blank",
        "text",
    ]
    left = pd.DataFrame(
        dict(source_split=["test"], embedding_id=[5], model_name=["cheap"], qid=["a"])
    )
    right = left.rename(columns={"qid": "source_qid"}).assign(status="blank")
    assert join_status(left, right).status.iloc[0] == "blank"
    for a, b in [
        (pd.concat([left, left]), right),
        (left, pd.concat([right, right])),
        (left, right.iloc[:0]),
        (left, right.assign(source_qid="b")),
    ]:
        with pytest.raises(ValueError):
            join_status(a, b)


def test_negative_cost_and_ties():
    scores = {"gain67": np.array([[0.0, 0.0], [-0.01, -0.02], [0.2, 0.2], [0.01, 0.03]])}
    plan = Plan("gain67", Rule("gain", 1.0))
    np.testing.assert_array_equal(plan.first(scores, 4), [0, 1, 0, 0])
    assert fraction(0, 0.1, 0.1, True) == (0.0, False)
    assert fraction(0.2, 0.1, 0.0, False) == (0.0, True)
    assert fraction(0.2, 0.1, 0.0, True) == (1.0, True)
    assert fraction(0.12, 0.1, 0.04, True)[0] == pytest.approx(0.5)
    assert fraction(1, 0.1, 0.04, True) == (1.0, True)
    masked = paths(Plan("", fixed(0), 1.0), {}, np.zeros((4, 2), bool))
    assert not masked[:, 2].any()


def panel():
    rng = np.random.default_rng(172)
    n = 260
    meta = pd.DataFrame(
        dict(
            split=["train"] * 160 + ["validation"] * 50 + ["test"] * 50,
            family=np.tile(["A", "B"], n // 2),
            cluster=np.arange(n),
        )
    )
    features = {"4": rng.integers(0, 5, (n, 4)), "67": rng.normal(size=(n, 67))}
    tokens = rng.integers(10, 101, size=(n, 2, 2))
    y = rng.integers(0, 2, size=(n, 2)).astype(float)
    blank = np.zeros_like(y, dtype=bool)
    blank[::4, 0] = True
    y[blank] = 0
    return meta, features, tokens, y, blank


def test_held_out_perturbation_and_replay_boundary():
    meta, x, tokens, y, blank = panel()
    c = config() | {"seeds": [17]}
    fold = Fold.make(meta, "family")
    te = fold.test
    rates = np.array([[0.05, 0.2], [1.25, 1.25]])
    bill = cost(tokens, rates)
    seconds = np.full_like(bill, 1.0)
    traces, rules, _, models, plans = run_fold(meta, x, y, bill, blank, c, fold, smoke=True)
    scores = predictions(models, {k: v[te] for k, v in x.items()})
    for (target, name), plan in plans.items():
        if name in ONE:
            assert plan.retry == 0
        np.testing.assert_array_equal(paths(plan, scores, blank[te]), traces[target, name][0])
    # After fitting, corrupt all held-out outcomes and re-run calibration and decisions too.
    y[te] = 1 - y[te]
    seconds[te] = 1e5
    tokens[te] = tokens[te, ::-1] * 10000
    blank[te, 1] = True
    altered = cost(tokens, rates)
    changed, again, *_ = run_fold(meta, x, y, altered, blank, c, fold, smoke=True)
    assert rules == again
    for key, plan in plans.items():
        np.testing.assert_array_equal(traces[key], changed[key])
        replay = Outcomes(y[te], altered[te], seconds[te], blank[te])
        np.testing.assert_array_equal(paths(plan, scores, replay.blank), traces[key][0])
    chosen = Plan("gain67", Rule("gain", 0.0), 1.0)
    inputs = {"gain67": np.array([[1.0, 0.0], [-1.0, 0.0]])}
    flags = np.zeros((2, 2), bool)
    before = paths(chosen, inputs, flags)
    flags[0, 0] = flags[1, 1] = True
    np.testing.assert_array_equal(paths(chosen, inputs, flags), before)
    flags[1, 0] = True
    after = paths(chosen, inputs, flags)
    np.testing.assert_array_equal(before[:, 1], after[:, 1])
    np.testing.assert_array_equal(after, [[0, 1, 0], [0, 0, 1]])


def test_calibration_accounts_for_entire_bill_and_fit_isolation():
    meta, x, tokens, y, blank = panel()
    fold = Fold.make(meta, "family", "B")
    assert set(meta.family.iloc[np.r_[fold.train, fold.validation]]) == {"A"}
    c = config()
    bill = cost(tokens, np.array([[0.05, 0.2], [1.25, 1.25]]))
    with pytest.raises(ValueError):
        fit(x, y, bill, fold.test, fold.train, 17, c["router"])
    models = fit(x, y, bill, fold.train, fold.train, 17, c["router"])
    va = fold.validation
    scores = predictions(models, {k: v[va] for k, v in x.items()})
    caps = budgets(bill[va], c["targets"])
    plans = tune(scores, y[va], bill[va], blank[va, 0], caps, c["targets"])
    for (t, name), plan in plans.items():
        if plan.feasible:
            prob = paths(plan, scores, blank[va])
            actual = (
                (1 - prob[:, 1]) * bill[va, 0] + (prob[:, 1] + prob[:, 2]) * bill[va, 1]
            ).mean()
            assert actual <= caps[t] + 1e-14
    with pytest.raises(ValueError, match="No validation option"):
        tune(scores, y[va], bill[va], blank[va, 0], {"0%": 0}, [0])


def test_sequential_excluded_even_if_mislabeled():
    rows = pd.DataFrame(
        [
            dict(
                design="standard",
                target="25%",
                policy=name,
                family="all",
                allowance="one_call",
                feasible=True,
                quality=q,
                quality_lo=0.0,
                quality_hi=1.0,
                macro=q,
                usd_1k=0.1,
                cap_1k=0.1,
                deviation_1k=0.0,
                calls_1k=1000,
                mean_s=1,
                p50_s=1,
                p95_s=1,
            )
            for name, q in [
                ("gain67", 0.5),
                ("retry", 1.0),
                ("full_retry", 1.0),
                ("gain67_retry", 1.0),
            ]
        ]
    )
    table = decision_table(rows, "one_call")
    assert table.policy.tolist() == ["gain67"]
    assert table.quality_rank_within_allowance.tolist() == [1.0]


def test_matching_does_not_extrapolate():
    ref = np.array([[0, 2.0, 0], [0, 3.0, 0], [0, 5.0, 0], [0, 0.0, 0]])
    left = np.zeros_like(ref)
    right = np.array([[1, 4, 2], [1, 4, 2], [1, 4, 2], [1, 0, 2]])
    share, mix = segment(ref, left, right)
    np.testing.assert_array_equal(share[:2], [0.5, 0.75])
    assert np.isnan(mix[2:]).all()
