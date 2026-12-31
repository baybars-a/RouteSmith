import numpy as np

from evaluation.offline_replay import lookup, oracle


def test_manual_fixture():
    # Fixed cheap wins one of three for $4. Two upgrades cost $1 and $3.
    y = np.array([[1, 1], [0, 1], [0, 1]])
    c = np.array([[1, 4], [2, 3], [1, 4]])
    cheap = np.zeros(3, int)
    assert lookup(cheap, y).mean() == 1 / 3 and lookup(cheap, c).sum() == 4
    a = oracle(y, c, 5 / 3)
    assert lookup(a, y).mean() == 2 / 3 and lookup(a, c).sum() == 5
    assert lookup(oracle(y, c), y).sum() == 3 and lookup(oracle(y, c), c).sum() == 8
    assert oracle(y, c, 1) is None
