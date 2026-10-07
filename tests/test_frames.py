import numpy as np

from chrl.envs.frames import ego_to_world, update_goal, world_to_ego


def test_roundtrip():
    v = np.array([1.3, -0.4])
    assert np.allclose(world_to_ego(ego_to_world(v, 0.7), 0.7), v)


def test_heading_90_deg():
    assert np.allclose(ego_to_world(np.array([1.0, 0.0]), np.pi / 2), [0.0, 1.0], atol=1e-9)


def test_goal_reached_gives_zero():
    new = update_goal(np.array([1.0, 0.0]), np.zeros(2), 0.0, np.array([1.0, 0.0]), 0.0)
    assert np.allclose(new, 0.0)


def test_no_motion_keeps_goal():
    goal = np.array([1.0, 2.0])
    assert np.allclose(update_goal(goal, np.zeros(2), 0.3, np.zeros(2), 0.3), goal)


def test_pure_rotation():
    new = update_goal(np.array([1.0, 0.0]), np.zeros(2), 0.0, np.zeros(2), np.pi / 2)
    assert np.allclose(new, [0.0, -1.0], atol=1e-9)


def test_heading_wraparound():
    goal = np.array([1.0, 0.0])
    new = update_goal(goal, np.zeros(2), 3.1, np.zeros(2), -3.1)
    assert np.isclose(np.linalg.norm(new), 1.0)
    physical_turn = 2 * np.pi - 6.2  # 0,0831853 rad, nicht 6,2 rad
    angle = np.arctan2(new[1], new[0]) - np.arctan2(goal[1], goal[0])
    assert np.isclose(abs(angle), physical_turn, atol=1e-6)
