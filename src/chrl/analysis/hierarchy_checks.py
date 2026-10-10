import torch  # noqa: F401  # muss unter Windows vor pandas & Co. geladen werden (sonst WinError 1114)
"""Hierarchie-Check: erreicht das Low-Level die Subziele, die das High-Level ihm geben kann?

Das Low-Level wird allein gemessen. Es bekommt ein Subziel in zufälliger Richtung und fester Entfernung, fährt ein
Segment (`k` Schritte) deterministisch und gilt als erfolgreich, wenn der Rest-Offset danach höchstens
`success_factor` mal die Startentfernung beträgt. Ohne ein Low-Level, das nahe Ziele zuverlässig erreicht, kann das
High-Level nichts lernen, und ein Vergleich von Baseline und CHRL sagt dann nichts über `b_t`.
"""
import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from chrl.agents.config import AgentConfig
from chrl.agents.sac import SACAgent
from chrl.hiro.config import HiroConfig
from chrl.hiro.segment import run_segment, validate_horizon

_GOAL_DIM = 2
_ACT_DIM = 2


class _Deterministic:
    """Das Low-Level ohne Aktionsrauschen (`run_segment` fragt sonst stochastisch)."""

    def __init__(self, agent):
        self._agent = agent

    def act(self, obs, deterministic=False):
        return self._agent.act(obs, True)


def _derived(seed: int, stream: int) -> int:
    return int(np.random.SeedSequence([seed, stream]).generate_state(1)[0])


def measure_low_level(env, low_agent, k: int, distances: Sequence[float], n_goals: int, seed: int,
                      success_factor: float = 0.5) -> pd.DataFrame:
    """Erfolgsquote und mittlerer Rest-Offset je Zielentfernung.

    Für jedes der `n_goals` Ziele wird die Umgebung mit eigenem Seed zurückgesetzt und eine Zielrichtung gezogen. Beide
    gelten für alle Entfernungen gleich (gepaarter Vergleich der Entfernungen).
    """
    distances = [float(d) for d in distances]
    if n_goals < 1:
        raise ValueError(f"n_goals muss mindestens 1 sein, ist {n_goals}")
    if not distances or any(not math.isfinite(d) or d <= 0 for d in distances):
        raise ValueError(f"Die Zielentfernungen müssen positive Zahlen sein, sind {distances}")
    if not success_factor > 0:
        raise ValueError(f"success_factor muss positiv sein, ist {success_factor}")
    agent = _Deterministic(low_agent)
    angles = np.random.default_rng(_derived(seed, 1)).uniform(0.0, 2.0 * np.pi, size=n_goals)
    rng = np.random.default_rng(_derived(seed, 2))  # nur für `run_segment`, Aktionen sind nie zufällig
    rows = []
    for distance in distances:
        finals = np.zeros(n_goals)
        for i, angle in enumerate(angles):
            obs, info = env.reset(seed=_derived(seed, 1000 + i))
            goal = distance * np.array([np.cos(angle), np.sin(angle)])
            seg = run_segment(env, agent, obs, info["pose"], goal, k, rng)
            finals[i] = np.linalg.norm(seg.goals[seg.valid_len])
        rows.append({
            "distance": distance,
            "success_rate": float((finals <= success_factor * distance).mean()),
            "mean_final_dist": float(finals.mean()),
        })
    return pd.DataFrame(rows, columns=["distance", "success_rate", "mean_final_dist"])


def _read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("config_hash", None)
    return data


def low_level_success(model_path: Path, env_cfg: dict, distances: Sequence[float], n_goals: int, seed: int,
                      success_factor: float = 0.5, env=None) -> pd.DataFrame:
    """Low-Level aus `model.pt` laden und messen. Agent- und Hierarchie-Konfiguration stehen im Laufordner.

    `env_cfg` nennt `episode_len` (sowie `env_id` und `budget`, falls keine Umgebung übergeben wird). Eine übergebene
    Umgebung gehört dem Aufrufer, eine selbst erzeugte wird geschlossen.
    """
    model_path = Path(model_path)
    agent_raw = _read_json(model_path.parent / "agent_config.json")
    agent_raw["hidden_sizes"] = tuple(agent_raw["hidden_sizes"])
    cfg = AgentConfig(**agent_raw)
    hiro = HiroConfig(**_read_json(model_path.parent / "hiro_config.json"))
    validate_horizon(int(env_cfg["episode_len"]), hiro.k)
    owns_env = env is None
    if owns_env:
        from chrl.envs.factory import make_env  # erst hier: lädt den Simulator

        env = make_env(env_cfg.get("env_id", "SafetyPointGoal1-v0"), int(env_cfg["episode_len"]),
                       float(env_cfg.get("budget", 25.0)))
    try:
        obs_dim = env.observation_space.shape[0]
        low = SACAgent(cfg, obs_dim + _GOAL_DIM, _ACT_DIM, use_cost=False, seed=0)
        low.load_state_dict(torch.load(model_path, weights_only=False)["low"])
        return measure_low_level(env, low, hiro.k, distances, n_goals, seed, success_factor)
    finally:
        if owns_env:
            env.close()


def check_rule(df: pd.DataFrame, rule: dict) -> dict:
    """Erfolgsquote je Entfernung gegen die Mindestwerte `rule["min_success"]` ({Entfernung: Mindestquote}) prüfen."""
    minimums = rule.get("min_success")
    if not minimums:
        raise ValueError("Die Regel nennt keine Mindestquoten (min_success)")
    reasons = []
    for distance, minimum in minimums.items():
        row = df[np.isclose(df["distance"], float(distance))]
        if row.empty:
            reasons.append(f"Entfernung {float(distance)}: fehlt in der Messung")
            continue
        rate = float(row["success_rate"].iloc[0])
        if not math.isfinite(rate):
            reasons.append(f"Entfernung {float(distance)}: Erfolgsquote nicht endlich")
        elif rate < minimum:
            reasons.append(f"Entfernung {float(distance)}: Erfolgsquote {rate:.2f} unter dem Mindestwert {minimum:.2f}")
    return {"passed": not reasons, "reasons": reasons}
