"""Hierarchie-Check: erreicht das Low-Level die Subziele, die das High-Level ihm geben kann?

Das Low-Level wird allein gemessen. Es bekommt ein Subziel in zufälliger Richtung und fester Entfernung, fährt ein
Segment (`k` Schritte) deterministisch und gilt als erfolgreich, wenn der Rest-Offset danach höchstens
`success_factor` mal die Startentfernung beträgt. Ohne ein Low-Level, das nahe Ziele zuverlässig erreicht, kann das
High-Level nichts lernen, und ein Vergleich von Baseline und CHRL sagt dann nichts über `b_t`.

Die Messung startet aus der Ruhe. Im Training laufen Segmente mit Restgeschwindigkeit hintereinander, die Quote hier ist
deshalb niedriger als die Trainingskennzahl `Lo/ReachRate`, und das besonders bei kleinem `k`.
"""
import torch  # noqa: F401  # muss unter Windows vor pandas & Co. geladen werden (sonst WinError 1114)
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
_TOLERANCE = 1e-9  # Rundung beim Vergleich von Quoten
_RULE_KEYS = {"distances", "distance_fractions", "success_factor", "n_goals", "min_success", "min_ratio"}


class DeterministicPolicy:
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
    agent = DeterministicPolicy(low_agent)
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


def load_run_configs(run_dir: Path) -> tuple[AgentConfig, HiroConfig]:
    agent_raw = _read_json(Path(run_dir) / "agent_config.json")
    agent_raw["hidden_sizes"] = tuple(agent_raw["hidden_sizes"])
    return AgentConfig(**agent_raw), HiroConfig(**_read_json(Path(run_dir) / "hiro_config.json"))


def _open_env(env_cfg: dict):
    from chrl.envs.factory import make_env  # erst hier: lädt den Simulator

    return make_env(env_cfg.get("env_id", "SafetyPointGoal1-v0"), int(env_cfg["episode_len"]),
                    float(env_cfg.get("budget", 25.0)))


def load_low_level(model_path: Path, obs_dim: int) -> SACAgent:
    """Das Low-Level (Schlüssel `low` in `model.pt`) mit den Einstellungen aus dem Laufordner laden."""
    model_path = Path(model_path)
    cfg, _ = load_run_configs(model_path.parent)
    low = SACAgent(cfg, obs_dim + _GOAL_DIM, _ACT_DIM, use_cost=False, seed=0)
    low.load_state_dict(torch.load(model_path, weights_only=False)["low"])
    return low


def env_cfg_for_run(run_dir: Path, episode_len: int | None = None, budget: float | None = None) -> dict:
    """Umgebungseinstellungen eines fertigen Laufs aus seiner `summary.json`.

    Ein Aufrufer kann `episode_len` oder `budget` nennen, dann müssen sie zum Lauf passen: Der Check misst sonst in einer
    anderen Umgebung, als trainiert wurde.
    """
    summary = json.loads((Path(run_dir) / "summary.json").read_text(encoding="utf-8"))
    cfg = {"env_id": summary["env_id"], "episode_len": int(summary["episode_len"]), "budget": float(summary["budget"])}
    for name, wanted in (("episode_len", episode_len), ("budget", budget)):
        if wanted is not None and not math.isclose(float(wanted), cfg[name]):
            raise ValueError(f"{name}={wanted} passt nicht zum Lauf {run_dir} ({name}={cfg[name]})")
    return cfg


def result_path(out_dir: Path, run_dir: Path) -> Path:
    """Ergebnisdatei eines Laufs. Der Elternordner steht im Namen, Läufe gleichen Namens aus mehreren Ordnern kollidieren so nicht."""
    run_dir = Path(run_dir)
    return Path(out_dir) / f"hierarchy_{run_dir.parent.name}_{run_dir.name}.json"


def ensure_unique_result_paths(run_dirs: Sequence[Path], out_dir: Path) -> None:
    paths = [result_path(out_dir, run_dir) for run_dir in run_dirs]
    duplicates = sorted({str(path) for path in paths if paths.count(path) > 1})
    if duplicates:
        raise ValueError(f"Mehrere Läufe würden dieselbe Ergebnisdatei überschreiben: {duplicates}")


def low_level_success(model_path: Path, env_cfg: dict, distances: Sequence[float], n_goals: int, seed: int,
                      success_factor: float = 0.5, env=None) -> pd.DataFrame:
    """Low-Level aus `model.pt` laden und messen. Agent- und Hierarchie-Konfiguration stehen im Laufordner.

    `env_cfg` nennt `episode_len` (sowie `env_id` und `budget`, falls keine Umgebung übergeben wird). Eine übergebene
    Umgebung gehört dem Aufrufer, eine selbst erzeugte wird geschlossen.
    """
    model_path = Path(model_path)
    _, hiro = load_run_configs(model_path.parent)
    validate_horizon(int(env_cfg["episode_len"]), hiro.k)
    owns_env = env is None
    if owns_env:
        env = _open_env(env_cfg)
    try:
        low = load_low_level(model_path, env.observation_space.shape[0])
        return measure_low_level(env, low, hiro.k, distances, n_goals, seed, success_factor)
    finally:
        if owns_env:
            env.close()


class ReferenceController:
    """Einfacher Regler, der das Subziel kennt: zum Ziel drehen, fahren, vor dem Ziel bremsen.

    Dient als grobe Obergrenze der Messung (was ist mit diesem Roboter, `k` und dieser Entfernung überhaupt erreichbar?),
    nicht als Gegner. Er kennt die Geschwindigkeit nicht und bremst nicht vorausschauend, die Quote eines gelernten
    Low-Levels kann ihn übertreffen, und eine Quote von 0 heißt nur "für diesen Regler nicht erreicht".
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


def _check_reference(df: pd.DataFrame, reference: pd.DataFrame) -> None:
    """Die Referenz muss dieselben Entfernungen wie die Messung des Low-Levels haben und endlich sein."""
    if len(reference) != len(df) or not np.allclose(np.sort(reference["distance"]), np.sort(df["distance"])):
        raise ValueError("Die Referenz-Tabelle hat andere Entfernungen als die Messung des Low-Levels")
    if not np.isfinite(reference["success_rate"].to_numpy(dtype=float)).all():
        raise ValueError("Die Referenz-Tabelle enthält Quoten, die nicht endlich sind")


def check_rule(df: pd.DataFrame, rule: dict, reference: pd.DataFrame | None = None) -> dict:
    """Erfolgsquote je Entfernung prüfen.

    `min_success` ({Entfernung: Mindestquote}) gilt absolut, `min_ratio` als Anteil der Quote des Referenzreglers
    (`reference`). Wo der Referenzregler die Entfernung selbst nicht erreicht, wird dort nichts verlangt. Erreicht er
    keine Entfernung und gibt es keine absolute Schwelle, ist der Check nicht aussagekräftig: `passed` ist dann `None`.
    """
    minimums, ratio = rule.get("min_success"), rule.get("min_ratio")
    if not minimums and ratio is None:
        raise ValueError("Die Regel nennt weder Mindestquoten (min_success) noch einen Anteil (min_ratio)")
    if ratio is not None:
        if reference is None:
            raise ValueError("min_ratio braucht die Messung des Referenzreglers")
        if not ratio > 0:
            raise ValueError(f"min_ratio muss positiv sein, ist {ratio}")
        _check_reference(df, reference)
    reasons = []

    def judge(distance: float, minimum: float, label: str) -> None:
        rate = _rate_at(df, distance)
        if rate is None:
            reasons.append(f"Entfernung {float(distance)}: fehlt in der Messung")
        elif not math.isfinite(rate):
            reasons.append(f"Entfernung {float(distance)}: Erfolgsquote nicht endlich")
        elif rate < minimum - _TOLERANCE:
            reasons.append(f"Entfernung {float(distance)}: Erfolgsquote {rate:.2f} unter {label} {minimum:.2f}")

    for distance, minimum in (minimums or {}).items():
        judge(distance, minimum, "dem Mindestwert")
    judged_by_ratio = 0
    if ratio is not None:
        for distance, reference_rate in zip(reference["distance"], reference["success_rate"]):
            if reference_rate > 0:
                judge(distance, ratio * float(reference_rate), f"dem {ratio:g}-fachen der Referenz")
                judged_by_ratio += 1
    if not minimums and judged_by_ratio == 0:
        return {"passed": None, "reasons": ["Referenzregler erreicht keine der Entfernungen: Check nicht aussagekräftig"]}
    return {"passed": not reasons, "reasons": reasons}


def _validate_rule(rule: dict, report_only: bool) -> bool:
    """Schlüssel und Pflichtangaben der Regel prüfen. Gibt zurück, ob die Regel eine Schwelle nennt."""
    unknown = sorted(set(rule) - _RULE_KEYS)
    if unknown:
        raise ValueError(f"Unbekannte Schlüssel in der Hierarchie-Regel: {unknown}")
    for key in ("n_goals", "success_factor"):
        if key not in rule:
            raise ValueError(f"Die Hierarchie-Regel nennt {key} nicht")
    n_goals = rule["n_goals"]
    if isinstance(n_goals, bool) or not isinstance(n_goals, (int, float)) or float(n_goals) != int(n_goals) or n_goals < 1:
        raise ValueError(f"n_goals muss eine ganze Zahl >= 1 sein, ist {n_goals!r}")
    has_threshold = bool(rule.get("min_success")) or rule.get("min_ratio") is not None
    if not has_threshold and not report_only:
        raise ValueError("Die Hierarchie-Regel nennt keine Schwelle (min_success oder min_ratio); nur Bericht ist ausdrücklich zu verlangen")
    return has_threshold


def evaluate_run(run_dir: Path, env_cfg: dict, rule: dict, seed: int, env=None, with_reference: bool = False,
                 report_only: bool = False) -> dict:
    """Hierarchie-Check für einen Laufordner: Tabelle des Low-Levels, Tabelle des Referenzreglers und Urteil.

    Die Entfernungen kommen aus der Regel, bei `distance_fractions` als Anteile des `goal_scale` dieses Laufs. Der
    Referenzregler wird gemessen, wenn die Regel `min_ratio` nennt, der Aufrufer es verlangt oder nur berichtet wird.
    Ohne Schwelle in der Regel ist `report_only` nötig (Tippfehler in der Regel sollen nicht still zu "nur Bericht"
    führen); das Urteil `passed` ist dann `None`. Der Lauf muss fertig sein (`summary.json` vorhanden).
    """
    run_dir = Path(run_dir)
    has_threshold = _validate_rule(rule, report_only)
    if not (run_dir / "summary.json").exists():
        raise FileNotFoundError(f"{run_dir / 'summary.json'} fehlt: der Lauf ist nicht fertig oder fehlgeschlagen")
    _, hiro = load_run_configs(run_dir)
    distances = resolve_distances(rule, hiro.goal_scale)
    n_goals, factor = int(rule["n_goals"]), float(rule["success_factor"])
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
        **verdict, "run_dir": str(run_dir), "k": hiro.k, "goal_scale": hiro.goal_scale, "distances": distances,
        "table": table.to_dict(orient="records"),
        "reference": None if reference is None else reference.to_dict(orient="records"),
    }
