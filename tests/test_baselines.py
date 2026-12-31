import numpy as np

from evaluation.budget_evaluation import calibrate, mixture, pareto
from evaluation.offline_replay import lookup, shuffle, uniform


def test_mix_and_seed():
    a = uniform(50, 4, 2)
    np.testing.assert_array_equal(a, uniform(50, 4, 2))
    draws = shuffle(a, 5, 100)
    assert all(np.array_equal(np.sort(row), np.sort(a)) for row in draws)
    assert lookup(draws, np.arange(50)[:, None] * np.arange(4)).sum(axis=1).std() > 0


def test_threshold_and_frontier():
    x = np.array([[1], [2], [3], [4]])
    y = np.array([[1, 0], [1, 0], [0, 1], [0, 1]])
    c = np.tile([1, 3], (4, 1))
    rules = calibrate("length", x, y, c, c.mean(0), {"low": 1, "high": 2})
    assert rules["high"].decide(x).tolist() == [0, 0, 1, 1]
    assert rules["low"].decide(x).tolist() == [0] * 4
    assert pareto(np.array([1, 2, 2, 3]), np.array([0, 0, 1, 1])).tolist() == [True, False, True, False]
    p = np.array([[1.0, 2.0], [2.0, 4.0]])
    assert mixture(p, 1.5) == 3 and np.isnan(mixture(p, 3))
