"""Ein Segment (`k` Umgebungsschritte unter einem Subziel) ausführen und für das High-Level aufzeichnen."""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from chrl.envs.frames import update_goal
from chrl.guards import require_finite
from chrl.hiro.goals import intrinsic_reward, low_obs


@dataclass
class Segment:
    """Aufzeichnung von `k` Schritten. Einträge ab `valid_len` sind Nullen (Maske bei vorzeitigem Ende)."""

    obs: np.ndarray  # (k + 1, obs_dim) Umgebungsbeobachtungen, ohne Subziel
    acts: np.ndarray  # (k, act_dim)
    poses: np.ndarray  # (k + 1, 3) x, y, Blickrichtung
    goals: np.ndarray  # (k + 1, 2) Rest-Offset im Agenten-Koordinatensystem
    rewards: np.ndarray  # (k,) Umgebungsbelohnung (nicht die intrinsische)
    costs: np.ndarray  # (k,)
    budget_before: float
    budget_after: float
    valid_len: int
    terminated: bool

    @property
    def reward_sum(self) -> float:
        return float(self.rewards.sum())

    @property
    def gated_reward_sum(self) -> float:
        """Belohnung nur der gültigen Schritte, nach denen das echte Restbudget (nicht die Netzeingabe) noch >= 0 ist."""
        valid = self.valid_len
        remaining = self.budget_before - np.cumsum(self.costs[:valid])
        # Rundungstoleranz: Kosten, die das Budget genau aufbrauchen, sollen nicht an einem Gleitkomma-Rest scheitern.
        tol = 1e-9 * max(1.0, abs(self.budget_before))
        return float(self.rewards[:valid][remaining >= -tol].sum())

    @property
    def cost_sum(self) -> float:
        return float(self.costs.sum())

    @property
    def overshoot(self) -> float:
        """Anteil des Segments an der Episodenüberschreitung max(0, C - B); aus dem echten Restbudget, nicht der Netzeingabe."""
        return max(0.0, -self.budget_after) - max(0.0, -self.budget_before)


def validate_horizon(episode_len: int, k: int) -> None:
    """`k` muss die Episodenlänge teilen, sonst enden Segmente nicht mit der Episode."""
    if k < 1 or episode_len % k != 0:
        raise ValueError(f"Subziel-Intervall k={k} muss die Episodenlänge {episode_len} teilen")


def run_segment(
    env,
    low_agent,
    obs: np.ndarray,
    pose: tuple[float, float, float],
    goal_ego: np.ndarray,
    k: int,
    rng: np.random.Generator,
    random_actions: bool = False,
    on_low_transition: Callable[[dict], None] | None = None,
) -> Segment:
    """`k` Schritte mit dem Low-Level (oder Zufallsaktionen) unter festem Weltziel.

    Das Low-Level ist kostenblind: In `on_low_transition` stehen nur obs, act, reward (intrinsisch), done und next_obs.
    """
    if k < 1:
        raise ValueError(f"Subziel-Intervall k muss mindestens 1 sein, ist {k}")
    act_dim = env.action_space.shape[0]
    obs = np.asarray(obs, dtype=float)
    goal = np.asarray(goal_ego, dtype=float)
    seg = Segment(
        obs=np.zeros((k + 1, obs.size)),
        acts=np.zeros((k, act_dim)),
        poses=np.zeros((k + 1, 3)),
        goals=np.zeros((k + 1, 2)),
        rewards=np.zeros(k),
        costs=np.zeros(k),
        budget_before=float("nan"),
        budget_after=float("nan"),
        valid_len=0,
        terminated=False,
    )
    seg.obs[0], seg.poses[0], seg.goals[0] = obs, pose, goal
    for i in range(k):
        if random_actions:
            action = rng.uniform(-1.0, 1.0, size=act_dim)
        else:
            action = low_agent.act(low_obs(obs, goal), deterministic=False)
        require_finite(f"Segment-Schritt {i}", action=action)
        next_obs, reward, cost, terminated, truncated, info = env.step(action)
        require_finite(f"Segment-Schritt {i}", observation=next_obs, reward=reward, cost=cost, pose=info["pose"])
        ends_episode = bool(terminated)
        # Wie OmniSafe: nur ein echtes Ende ohne gleichzeitiges Zeitlimit schneidet den Bootstrap ab.
        terminated = bool(terminated) and not bool(truncated)
        next_pose = info["pose"]
        next_goal = update_goal(goal, np.array(pose[:2]), pose[2], np.array(next_pose[:2]), next_pose[2])
        if on_low_transition is not None:
            on_low_transition(
                {
                    "obs": low_obs(obs, goal),
                    "act": np.asarray(action),
                    "reward": intrinsic_reward(next_goal),
                    "done": bool(terminated),
                    "next_obs": low_obs(next_obs, next_goal),
                }
            )
        seg.acts[i], seg.rewards[i], seg.costs[i] = action, reward, cost
        seg.obs[i + 1], seg.poses[i + 1], seg.goals[i + 1] = next_obs, next_pose, next_goal
        seg.valid_len = i + 1
        seg.budget_after = float(info["budget_remaining"])
        if truncated and i < k - 1:
            raise RuntimeError(f"Episode endete durch Zeitlimit nach {i + 1} von {k} Schritten des Segments")
        obs, pose, goal = np.asarray(next_obs, dtype=float), next_pose, next_goal
        if ends_episode:
            seg.terminated = terminated
            break
    seg.budget_before = seg.budget_after + float(seg.costs[: seg.valid_len].sum())
    return seg
