import numpy as np
import pytest

from chrl.hiro.goals import clip_goal, intrinsic_reward, low_obs, scale_goal


def test_scale_goal_scales_each_axis_and_stays_in_the_square():
    assert scale_goal(np.array([1.0, 1.0]), scale=2.0) == pytest.approx([2.0, 2.0])
    assert scale_goal(np.array([-0.9, 0.5]), scale=2.0) == pytest.approx([-1.8, 1.0])


def test_scale_goal_is_linear_inside_the_square():
    assert scale_goal(np.array([0.3, 0.4]), scale=2.0) == pytest.approx([0.6, 0.8])


def test_intrinsic_reward_zero_at_goal_negative_elsewhere():
    assert intrinsic_reward(np.zeros(2)) == 0.0
    assert intrinsic_reward(np.array([3.0, 4.0])) == pytest.approx(-5.0)


def test_low_obs_appends_goal():
    obs, goal = np.arange(60, dtype=float), np.array([1.0, -1.0])
    result = low_obs(obs, goal)
    assert result.shape == (62,)
    assert np.array_equal(result[:60], obs) and np.array_equal(result[60:], goal)


def test_scale_goal_rejects_nonfinite_action():
    with pytest.raises(ValueError):
        scale_goal(np.array([np.nan, 0.0]), scale=2.0)


def test_clip_goal_limits_each_axis_batched_and_keeps_inner_offsets():
    clipped = clip_goal(np.array([[3.0, 0.5], [-5.0, -5.0], [0.3, 0.4]]), scale=2.0)
    assert clipped == pytest.approx(np.array([[2.0, 0.5], [-2.0, -2.0], [0.3, 0.4]]))
