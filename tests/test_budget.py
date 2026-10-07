import numpy as np

from chrl.envs.budget import BudgetTracker, high_level_obs


def test_decrements():
    tracker = BudgetTracker(25.0)
    tracker.reset()
    assert tracker.update(1.0) == 24.0
    assert tracker.update(2.0) == 22.0


def test_negative_budget_keeps_obs_finite():
    tracker = BudgetTracker(2.0)
    tracker.reset()
    tracker.update(5.0)
    obs = high_level_obs(np.zeros(60), tracker.remaining, True)
    assert obs.shape == (61,)
    assert np.isfinite(obs).all()
    assert obs[-1] == -3.0


def test_reset_restores_budget():
    tracker = BudgetTracker(25.0)
    tracker.update(10.0)
    tracker.reset()
    assert tracker.remaining == 25.0


def test_switch_off_leaves_obs_unchanged():
    obs = np.arange(60, dtype=float)
    out = high_level_obs(obs, 10.0, False)
    assert out.shape == (60,)
    assert (out == obs).all()


def test_only_difference_is_last_entry():
    obs = np.arange(60, dtype=float)
    without = high_level_obs(obs, 7.0, False)
    with_budget = high_level_obs(obs, 7.0, True)
    assert (with_budget[:-1] == without).all()
    assert with_budget[-1] == 7.0
