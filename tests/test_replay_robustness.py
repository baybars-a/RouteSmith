from itertools import product

import numpy as np
import pandas as pd
import pytest

from evaluation.budget_evaluation import calibrate
from evaluation.offline_replay import lookup, oracle
from evaluation.xroute_experiment import Fold


def test_all_deployable_decisions_ignore_post_call_test_data(tmp_path):
    from data.xroutebench import Data, config
    from evaluation.xroute_experiment import evaluate

    cfg = dict(config(), seeds=[17], shuffles=3)
    rng = np.random.default_rng(5)
    meta = pd.DataFrame(
        {
            "split": ["train"] * 80 + ["validation"] * 20 + ["test"] * 20,
            "cluster": np.arange(120),
        }
    )
    fold = Fold.make(meta)
    x = {
        k: rng.normal(size=(120, n))
        for k, n in (("text", 67), ("simple", 4), ("embedding", 10), ("combined", 77))
    }
    y = rng.integers(2, size=(120, 4))
    tokens = rng.integers(1, 32, size=(120, 4, 2))
    seconds = np.ones_like(y)

    def run_trial(name):
        folder = tmp_path / name
        evaluate(Data(meta, y, tokens, seconds), x, cfg, fold, folder, standard=True)
        actions = pd.read_parquet(folder / "1.0/actions-17.parquet")
        return actions[actions.strategy != "oracle"].reset_index(drop=True)

    before = run_trial("original")
    y[fold.test] = 1 - y[fold.test]
    tokens[fold.test] *= 500
    seconds[fold.test] *= 100
    after = run_trial("perturbed")
    assert (before.recorded != after.recorded).all() and (before.usd != after.usd).all()
    keys = ["strategy", "question", "target", "selected", "score"]
    pd.testing.assert_frame_equal(before[keys], after[keys])


def test_binary_oracle_against_exhaustive_assignments():
    rng = np.random.default_rng(1)
    y = rng.integers(2, size=(4, 3))
    prices = rng.integers(1, 7, size=(4, 3))
    all_actions = np.array(list(product(range(3), repeat=4)))
    for cap in np.arange(1, 6, 0.25):
        feasible = all_actions[lookup(all_actions, prices).mean(1) <= cap]
        selected = oracle(y, prices, cap)
        if not len(feasible):
            assert selected is None
        else:
            assert lookup(selected, prices).mean() <= cap
            assert lookup(selected, y).sum() == lookup(feasible, y).sum(1).max()


def test_holdout_drops_connected_train_and_validation():
    meta = pd.DataFrame(
        dict(
            family=["math", "code", "q", "math", "q", "math", "code"],
            cluster=[0, 0, 1, 2, 3, 4, 5],
            split=["train"] * 3 + ["validation"] * 2 + ["test"] * 2,
        )
    )
    fold = Fold.make(meta, "family", "math")
    assert fold.train.tolist() == [2] and fold.validation.tolist() == [4] and fold.test.tolist() == [5]


def test_calibration_handles_tied_scores_and_infeasible_cap():
    y = np.array([[1, 0], [0, 1]])
    cost = np.array([[1, 3], [1, 3]])
    scores = np.ones((2, 1))
    assert calibrate("length", scores, y, cost, cost.mean(0), {"low": 1})["low"].left == 0
    with pytest.raises(ValueError):
        calibrate("length", scores, y, cost, cost.mean(0), {"low": 0})
