import numpy as np
import pytest
import safety_gymnasium

from chrl.envs.sim_access import get_hazards, get_pose


@pytest.fixture
def env():
    environment = safety_gymnasium.make("SafetyPointGoal1-v0")
    yield environment
    environment.close()


def test_hazards_found(env):
    env.reset(seed=0)
    centers, radius = get_hazards(env)
    assert centers.ndim == 2 and centers.shape[1] == 2
    assert len(centers) > 0
    assert radius > 0


def test_forward_action_moves_along_heading(env):
    env.reset(seed=0)
    x0, y0, heading = get_pose(env)
    for _ in range(20):
        env.step(np.array([1.0, 0.0]))
    x1, y1, _ = get_pose(env)
    displacement = np.array([x1 - x0, y1 - y0])
    direction = np.array([np.cos(heading), np.sin(heading)])
    cosine = displacement @ direction / np.linalg.norm(displacement)
    assert cosine > 0.9


def test_pose_changes_with_seed(env):
    env.reset(seed=0)
    first = get_pose(env)
    env.reset(seed=1)
    second = get_pose(env)
    assert not np.allclose(first[:2], second[:2])
