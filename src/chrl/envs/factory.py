"""Umgebung mit einstellbarer Episodenlänge, Pose und Restbudget in `info`."""
import gymnasium as gym
import safety_gymnasium

from chrl.envs.budget import BudgetTracker
from chrl.envs.sim_access import get_pose


class PoseBudgetWrapper(gym.Wrapper):
    """Legt Pose und Restbudget in `info` und setzt das Budget bei jedem Reset zurück.

    Der Wrapper ändert weder Beobachtung noch Belohnung. Er führt nur Buch.
    """

    def __init__(self, env: gym.Env, budget: float):
        super().__init__(env)
        self.tracker = BudgetTracker(budget)

    def _augment(self, info: dict) -> dict:
        info = dict(info)
        info["pose"] = get_pose(self.env)
        info["budget_remaining"] = self.tracker.remaining
        return info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.tracker.reset()
        return obs, self._augment(info)

    def step(self, action):
        obs, reward, cost, terminated, truncated, info = self.env.step(action)
        self.tracker.update(cost)
        return obs, reward, cost, terminated, truncated, self._augment(info)


def make_env(
    env_id: str = "SafetyPointGoal1-v0", episode_len: int = 1000, budget: float = 25.0
) -> gym.Env:
    """Safety-Gymnasium-Umgebung mit Episodenlänge `episode_len` (beide Abbruchmechanismen gesetzt)."""
    env = safety_gymnasium.make(env_id, max_episode_steps=episode_len)
    env.unwrapped.task.num_steps = episode_len
    return PoseBudgetWrapper(env, budget)
