import numpy as np
import pytest

from chrl.analysis.metrics import bootstrap_ci, constraint_satisfaction_rate, mean_cost


def test_csr():
    assert constraint_satisfaction_rate([10, 30, 25], 25) == pytest.approx(2 / 3)


def test_mean_cost():
    assert mean_cost([10, 20, 30]) == 20.0


def test_ci_constant_data():
    assert bootstrap_ci([5, 5, 5]) == (5.0, 5.0)


def test_ci_reproducible_with_seed():
    data = [1.0, 2.0, 3.0, 10.0]
    assert bootstrap_ci(data, seed=1) == bootstrap_ci(data, seed=1)


def test_ci_brackets_mean():
    data = np.random.default_rng(0).normal(50, 5, size=30)
    low, high = bootstrap_ci(data)
    assert low < data.mean() < high
