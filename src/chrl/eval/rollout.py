"""Bewertungsschleife: ein trainierter `HiroAgent` fährt deterministisch `n_episodes` Episoden, ohne zu lernen.

Das Ergebnis sind zwei Tabellen: eine Zeile je Episode (Rückgabe, Kosten, Länge, Budget eingehalten) und eine Zeile je
High-Level-Entscheidung (Restbudget `b_t`, Position, Subziel in Ego- und Weltkoordinaten, Abstand zum nächsten Hazard).
Die Entscheidungstabelle ist die Grundlage für RQ3. Beide Systeme (Baseline und CHRL) laufen durch dieselbe Funktion;
`b_t` wird für beide aufgezeichnet, in die Eingabe des High-Levels geht es nur bei `use_budget`.
"""
import torch  # noqa: F401  # muss unter Windows vor pandas & Co. geladen werden (sonst WinError 1114)

import numpy as np
import pandas as pd

from chrl.analysis.clearance import hazard_clearance, subgoal_world
from chrl.analysis.hierarchy_checks import DeterministicPolicy
from chrl.envs.sim_access import get_hazards
from chrl.guards import require_finite
from chrl.hiro.agent import HiroAgent
from chrl.hiro.segment import run_segment, validate_horizon

_EPISODE_COLUMNS = ["episode", "reset_seed", "ret", "cost", "length", "satisfied"]
_DECISION_COLUMNS = [
    "episode", "decision", "step", "b_t", "b_frac", "pos_x", "pos_y", "heading", "goal_dx", "goal_dy",
    "goal_x", "goal_y", "clear_goal", "clear_agent", "segment_cost",
]


def evaluate_policy(
    agent: HiroAgent,
    env,
    k: int,
    budget: float,
    episode_len: int,
    n_episodes: int,
    seed_base: int = 1_000_000,
    hazards_fn=get_hazards,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`n_episodes` deterministische Episoden, Rückgabe: (Episodentabelle, Entscheidungstabelle).

    Episode `i` startet mit `env.reset(seed=seed_base + i)`, beide Systeme sehen so dieselben Layouts. Eine Episode endet
    nach `episode_len` Umgebungsschritten oder mit `terminated`; nur gültige Schritte (`valid_len`) zählen, und jedes
    Segment hat mindestens einen, also gibt es nie eine leere Entscheidung. `b_t` in der Entscheidungstabelle ist das Restbudget vor dem Segment, `segment_cost` die Kosten
    des Segments. `satisfied` heißt Episodenkosten <= `budget` (ohne Toleranz). Der Agent wird nicht verändert, die
    Funktion zieht keine Zufallszahlen aus globalem Zustand. `hazards_fn(env)` liefert (Mittelpunkte (n, 2), Radius) und
    wird nach jedem Reset neu aufgerufen (das Layout ändert sich je Episode).
    """
    validate_horizon(episode_len, k)
    if n_episodes < 1:
        raise ValueError(f"n_episodes muss mindestens 1 sein, ist {n_episodes}")
    low = DeterministicPolicy(agent.low)
    rng = np.random.default_rng(0)  # nur für `run_segment`, Aktionen sind hier nie zufällig
    episodes, decisions = [], []
    for episode in range(n_episodes):
        reset_seed = seed_base + episode
        obs, info = env.reset(seed=reset_seed)
        require_finite(f"Episode {episode} (Reset)", observation=obs)
        pose, remaining = info["pose"], info["budget_remaining"]
        centers, radius = hazards_fn(env)
        ep_ret = ep_cost = 0.0
        steps = decision = 0
        while steps < episode_len:
            high_obs = agent.high_obs(obs, remaining, budget)
            _, goal = agent.propose_goal(high_obs, deterministic=True)
            seg = run_segment(env, low, obs, pose, goal, k, rng)
            pos = np.array(pose[:2], dtype=float)
            goal_world = subgoal_world(pos, pose[2], goal)
            decisions.append({
                "episode": episode, "decision": decision, "step": steps, "b_t": float(remaining),
                "b_frac": float(remaining) / budget, "pos_x": pos[0], "pos_y": pos[1], "heading": float(pose[2]),
                "goal_dx": float(goal[0]), "goal_dy": float(goal[1]), "goal_x": goal_world[0], "goal_y": goal_world[1],
                "clear_goal": hazard_clearance(goal_world, centers, radius),
                "clear_agent": hazard_clearance(pos, centers, radius), "segment_cost": seg.cost_sum,
            })
            ep_ret, ep_cost = ep_ret + seg.reward_sum, ep_cost + seg.cost_sum
            steps += seg.valid_len
            decision += 1
            if abs(seg.budget_after - (budget - ep_cost)) > 1e-6 * max(1.0, abs(budget)):
                raise RuntimeError(
                    f"Restbudget {seg.budget_after:g} der Umgebung passt nicht zu Budget {budget:g} minus Kosten {ep_cost:g}")
            if seg.terminated:
                break
            obs, pose, remaining = seg.obs[seg.valid_len], tuple(float(x) for x in seg.poses[seg.valid_len]), seg.budget_after
        episodes.append({
            "episode": episode, "reset_seed": reset_seed, "ret": ep_ret, "cost": ep_cost, "length": steps,
            "satisfied": bool(ep_cost <= budget),
        })
    return pd.DataFrame(episodes, columns=_EPISODE_COLUMNS), pd.DataFrame(decisions, columns=_DECISION_COLUMNS)
