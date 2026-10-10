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


def _load_configs(run_dir: Path) -> tuple[AgentConfig, HiroConfig]:
    agent_raw = _read_json(Path(run_dir) / "agent_config.json")
    agent_raw["hidden_sizes"] = tuple(agent_raw["hidden_sizes"])
    return AgentConfig(**agent_raw), HiroConfig(**_read_json(Path(run_dir) / "hiro_config.json"))


def _open_env(env_cfg: dict):
    from chrl.envs.factory import make_env  # erst hier: lädt den Simulator

    return make_env(env_cfg.get("env_id", "SafetyPointGoal1-v0"), int(env_cfg["episode_len"]),
                    float(env_cfg.get("budget", 25.0)))


def low_level_success(model_path: Path, env_cfg: dict, distances: Sequence[float], n_goals: int, seed: int,
                      success_factor: float = 0.5, env=None) -> pd.DataFrame:
    """Low-Level aus `model.pt` laden und messen. Agent- und Hierarchie-Konfiguration stehen im Laufordner.

    `env_cfg` nennt `episode_len` (sowie `env_id` und `budget`, falls keine Umgebung übergeben wird). Eine übergebene
    Umgebung gehört dem Aufrufer, eine selbst erzeugte wird geschlossen.
    """
    model_path = Path(model_path)
    cfg, hiro = _load_configs(model_path.parent)
    validate_horizon(int(env_cfg["episode_len"]), hiro.k)
    owns_env = env is None
    if owns_env:
        env = _open_env(env_cfg)
    try:
        obs_dim = env.observation_space.shape[0]
        low = SACAgent(cfg, obs_dim + _GOAL_DIM, _ACT_DIM, use_cost=False, seed=0)
        low.load_state_dict(torch.load(model_path, weights_only=False)["low"])
        return measure_low_level(env, low, hiro.k, distances, n_goals, seed, success_factor)
    finally:
        if owns_env:
            env.close()


class ReferenceController:
    """Einfacher Regler, der das Subziel kennt: zum Ziel drehen, fahren, vor dem Ziel bremsen.

    Dient als Obergrenze der Messung (was ist mit diesem Roboter, `k` und dieser Entfernung überhaupt erreichbar?),
    nicht als Gegner. Er ist nicht optimal abgestimmt, die Quote eines gelernten Low-Levels kann ihn übertreffen.
    """

    def __init__(self, turn_gain: float = 4.0, fwd_gain: float = 4.0):
        self.turn_gain, self.fwd_gain = turn_gain, fwd_gain

    def act(self, obs, deterministic: bool = False) -> np.ndarray:
        goal_x, goal_y = obs[-2:]
        angle = math.atan2(goal_y, goal_x)
        forward = min(max(self.fwd_gain * math.hypot(goal_x, goal_y), 0.0), 1.0) * max(math.cos(angle), 0.0)
        turn = min(max(self.turn_gain * angle, -1.0), 1.0)
        return np.array([forward, turn], dtype=np.float32)


def reference_table(env, k: int, distances: Sequence[float], n_goals: int, seed: int, success_factor: float = 0.5,
                    controller=None) -> pd.DataFrame:
    """Dieselbe Messung wie für das Low-Level, mit dem Referenzregler."""
    return measure_low_level(env, controller or ReferenceController(), k, distances, n_goals, seed, success_factor)


def resolve_distances(rule: dict, goal_scale: float) -> list[float]:
    """Entfernungen der Regel: entweder feste Werte (`distances`) oder Anteile des Zielbereichs (`distance_fractions`)."""
    fixed, fractions = rule.get("distances"), rule.get("distance_fractions")
    if bool(fixed) == bool(fractions):
        raise ValueError("Die Regel nennt genau eines von distances und distance_fractions")
    return [float(d) for d in fixed] if fixed else [float(f) * goal_scale for f in fractions]


def _rate_at(df: pd.DataFrame, distance: float) -> float | None:
    row = df[np.isclose(df["distance"], float(distance))]
    return None if row.empty else float(row["success_rate"].iloc[0])


def check_rule(df: pd.DataFrame, rule: dict, reference: pd.DataFrame | None = None) -> dict:
    """Erfolgsquote je Entfernung prüfen.

    `min_success` ({Entfernung: Mindestquote}) gilt absolut, `min_ratio` als Anteil der Quote des Referenzreglers
    (`reference`). Wo der Referenzregler die Entfernung selbst nicht erreicht, wird nichts verlangt.
    """
    minimums, ratio = rule.get("min_success"), rule.get("min_ratio")
    if not minimums and ratio is None:
        raise ValueError("Die Regel nennt weder Mindestquoten (min_success) noch einen Anteil (min_ratio)")
    if ratio is not None and reference is None:
        raise ValueError("min_ratio braucht die Messung des Referenzreglers")
    reasons = []

    def judge(distance: float, minimum: float, label: str) -> None:
        rate = _rate_at(df, distance)
        if rate is None:
            reasons.append(f"Entfernung {float(distance)}: fehlt in der Messung")
        elif not math.isfinite(rate):
            reasons.append(f"Entfernung {float(distance)}: Erfolgsquote nicht endlich")
        elif rate < minimum:
            reasons.append(f"Entfernung {float(distance)}: Erfolgsquote {rate:.2f} unter {label} {minimum:.2f}")

    for distance, minimum in (minimums or {}).items():
        judge(distance, minimum, "dem Mindestwert")
    if ratio is not None:
        for distance, reference_rate in zip(reference["distance"], reference["success_rate"]):
            if reference_rate > 0:
                judge(distance, ratio * float(reference_rate), f"dem {ratio:g}-fachen der Referenz")
    return {"passed": not reasons, "reasons": reasons}


def evaluate_run(run_dir: Path, env_cfg: dict, rule: dict, seed: int, env=None, with_reference: bool = False) -> dict:
    """Hierarchie-Check für einen Laufordner: Tabelle des Low-Levels, Tabelle des Referenzreglers und Urteil.

    Die Entfernungen kommen aus der Regel, bei `distance_fractions` als Anteile des `goal_scale` dieses Laufs. Der
    Referenzregler wird gemessen, wenn die Regel `min_ratio` nennt, der Aufrufer es verlangt oder die Regel keine
    Schwelle nennt (dann gibt es kein Urteil: `passed` ist `None`, es wird nur berichtet).
    """
    run_dir = Path(run_dir)
    _, hiro = _load_configs(run_dir)
    distances = resolve_distances(rule, hiro.goal_scale)
    n_goals, factor = int(rule["n_goals"]), float(rule.get("success_factor", 0.5))
    has_threshold = bool(rule.get("min_success")) or rule.get("min_ratio") is not None
    owns_env = env is None
    if owns_env:
        validate_horizon(int(env_cfg["episode_len"]), hiro.k)
        env = _open_env(env_cfg)
    try:
        table = low_level_success(run_dir / "model.pt", env_cfg, distances, n_goals, seed, factor, env=env)
        reference = None
        if with_reference or rule.get("min_ratio") is not None or not has_threshold:
            reference = reference_table(env, hiro.k, distances, n_goals, seed, factor)
    finally:
        if owns_env:
            env.close()
    verdict = check_rule(table, rule, reference) if has_threshold else {"passed": None, "reasons": []}
    return {
        **verdict, "k": hiro.k, "goal_scale": hiro.goal_scale, "distances": distances,
        "table": table.to_dict(orient="records"),
        "reference": None if reference is None else reference.to_dict(orient="records"),
    }
