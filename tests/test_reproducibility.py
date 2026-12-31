import numpy as np
import pytest

from data.xroutebench import config
from evaluation.statistical_analysis import weights
from models.replay import fit_heads


def test_bootstrap():
    w = weights(np.array([0, 0, 1, 2]), 100, 1)
    np.testing.assert_allclose(w.sum(axis=1), 1)
    np.testing.assert_array_equal(w[:, 0], w[:, 1])
    np.testing.assert_array_equal(w, weights(np.array([0, 0, 1, 2]), 100, 1))


def test_no_test_preprocessing_or_label_dependence():
    x = np.arange(12.0).reshape(-1, 1)
    y = x % 2
    train = np.arange(8)

    def fit(idx):
        return fit_heads(x, y, idx, train, "logreg", 1, config()["router"])

    with pytest.raises(ValueError):
        fit(np.arange(9))
    a = fit(train)
    assert a.models[0]["scale"].mean_[0] == 3.5
    y[8:] = 1 - y[8:]
    x[10:] += 1e6
    np.testing.assert_array_equal(fit(train).predict(x), a.predict(x))


def test_defaults():
    c = config()
    assert c["bootstrap"] >= 1000 and len(c["seeds"]) >= 5 and c["shuffles"] >= 100
    assert c["primary"] == 0.25
