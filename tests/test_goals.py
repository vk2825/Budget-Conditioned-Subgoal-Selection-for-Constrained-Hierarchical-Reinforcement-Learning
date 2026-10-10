import numpy as np
import pytest

from chrl.hiro.goals import intrinsic_reward, low_obs, scale_goal


def test_scale_goal_norm_bounded_and_direction_kept():
    goal = scale_goal(np.array([1.0, 1.0]), radius=2.0)
    assert np.linalg.norm(goal) == pytest.approx(2.0)
    assert np.degrees(np.arctan2(goal[1], goal[0])) == pytest.approx(45.0)


def test_scale_goal_inside_radius_is_linear():
    assert scale_goal(np.array([0.3, 0.4]), radius=2.0) == pytest.approx([0.6, 0.8])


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
        scale_goal(np.array([np.nan, 0.0]), radius=2.0)


def test_clip_goal_limits_the_norm_batched_and_keeps_shorter_offsets():
    from chrl.hiro.goals import clip_goal

    clipped = clip_goal(np.array([[3.0, 4.0], [0.3, 0.4]]), radius=2.0)
    assert clipped[0] == pytest.approx([1.2, 1.6]) and np.linalg.norm(clipped[0]) == pytest.approx(2.0)
    assert clipped[1] == pytest.approx([0.3, 0.4])
