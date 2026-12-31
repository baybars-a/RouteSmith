import numpy as np

from evaluation.xroute_experiment import policies
from models.replay import VARIANTS


def test_frozen_actions_have_no_test_outcome_argument():
    y = np.array([[1, 0, 1], [0, 1, 1]])
    x = np.array([[0.8, 0.3, 0.7], [0.1, 0.4, 0.7], [0.6, 0.7, 0.3]])
    costs = np.array([[1, 2, 3], [1, 2, 3]])
    choices = list(
        policies(
            {k: x for k in VARIANTS}, np.arange(3)[:, None], y, costs, costs.mean(0), {"a": 3}, 2, False
        )
    )
    assert [a.item() for _, name, a, _, _ in choices if name == "best_fixed"] == [2]
    assert all(a.shape == (1,) for _, _, a, _, _ in choices)
