import numpy as np
import pytest

from evaluation.cost_model import cost


def test_accounting():
    t = np.array([[[10, 5], [20, 3]]])
    p = np.array([[1, 2], [2, 4]])
    np.testing.assert_allclose(cost(t, p), [[0.000020, 0.000052]])
    with pytest.raises(ValueError):
        cost(t, p, "USD per thousand tokens")
