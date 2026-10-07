import numpy as np

from chrl.envs.factory import make_env


def _run_until_end(env, limit=3000):
    steps = 0
    info = {}
    truncated = False
    while steps < limit:
        _, _, _, terminated, truncated, info = env.step(np.zeros(2))
        steps += 1
        if terminated or truncated:
            break
    return steps, truncated, info


def test_truncates_at_episode_len():
    env = make_env(episode_len=20, budget=25.0)
    env.reset(seed=0)
    steps, truncated, _ = _run_until_end(env)
    assert steps == 20
    assert truncated


def test_budget_resets_after_truncation():
    env = make_env(episode_len=20, budget=25.0)
    env.reset(seed=0)
    _run_until_end(env)
    _, info = env.reset(seed=1)
    assert info["budget_remaining"] == 25.0


def test_info_has_pose_and_budget():
    env = make_env(episode_len=20, budget=25.0)
    _, info = env.reset(seed=0)
    assert len(info["pose"]) == 3
    assert info["budget_remaining"] == 25.0
    _, _, _, _, _, info = env.step(np.zeros(2))
    assert len(info["pose"]) == 3


def test_budget_decreases_by_cost():
    env = make_env(episode_len=500, budget=25.0)
    checked = False
    for seed in range(10):  # eine Episode suchen, in der wirklich Kosten anfallen
        env.reset(seed=seed)
        total = 0.0
        info = {}
        for _ in range(300):
            _, _, cost, terminated, truncated, info = env.step(np.array([1.0, 0.2]))
            total += float(cost)
            if terminated or truncated:
                break
        if total > 0.0:
            assert np.isclose(info["budget_remaining"], 25.0 - total)
            checked = True
            break
    assert checked, "In keiner der 10 Episoden fielen Kosten an, der Test prüft sonst nichts."
