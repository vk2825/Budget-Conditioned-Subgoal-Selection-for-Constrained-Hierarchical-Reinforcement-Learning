"""Bewertung eines fertigen Laufs: Modell laden, deterministisch fahren, drei Dateien in den Laufordner schreiben.

`eval_episodes.csv` (eine Zeile je Episode), `eval_decisions.csv` (eine Zeile je High-Level-Entscheidung) und
`eval_summary.json` (Mittelwerte und alles, was zur Zuordnung nötig ist) sind die Schnittstelle für die späteren
Auswertungen (Sweep-Tabellen, RQ3). Die Konfiguration kommt aus dem Laufordner, nicht vom Aufrufer; `use_budget`,
Episodenlänge, Budget und Umgebung stehen in der `summary.json` des Trainings.
"""
import torch  # noqa: F401  # muss unter Windows vor pandas & Co. geladen werden (sonst WinError 1114)
import hashlib
import json
import math
from pathlib import Path


from chrl.analysis.hierarchy_checks import env_cfg_for_run, load_run_configs, open_env
from chrl.envs.sim_access import get_hazards
from chrl.eval.rollout import evaluate_policy
from chrl.hiro.agent import HiroAgent
from chrl.hiro.segment import validate_horizon

EPISODES_FILE = "eval_episodes.csv"
DECISIONS_FILE = "eval_decisions.csv"
SUMMARY_FILE = "eval_summary.json"
_MATCH_KEYS = ("n_episodes", "seed_base", "model_sha256")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _training_summary(run_dir: Path) -> dict:
    """`summary.json` des Trainings und `model.pt` müssen da sein, sonst ist der Lauf nicht fertig."""
    for name in ("summary.json", "model.pt"):
        if not (run_dir / name).exists():
            raise FileNotFoundError(f"{run_dir / name} fehlt: der Lauf ist nicht fertig oder fehlgeschlagen")
    return json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))


def _require(summary: dict, key: str, run_dir: Path):
    if key not in summary:
        raise ValueError(f"{run_dir / 'summary.json'} nennt {key} nicht")
    return summary[key]


def find_stored_evaluation(run_dir: Path, n_episodes: int, seed_base: int) -> dict | None:
    """Gespeicherte Bewertung, wenn sie zu `n_episodes`, `seed_base` und dem jetzigen `model.pt` passt, sonst `None`.

    Fehlt eine der drei Dateien oder ist die Zusammenfassung unlesbar, gilt die Bewertung als nicht vorhanden.
    """
    run_dir = Path(run_dir)
    summary_path = run_dir / SUMMARY_FILE
    if not (run_dir / "model.pt").exists() or not all((run_dir / n).exists() for n in (SUMMARY_FILE, EPISODES_FILE, DECISIONS_FILE)):
        return None
    try:
        stored = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    wanted = {"n_episodes": n_episodes, "seed_base": seed_base, "model_sha256": _sha256(run_dir / "model.pt")}
    if not isinstance(stored, dict) or any(stored.get(key) != wanted[key] for key in _MATCH_KEYS):
        return None
    return stored


def evaluate_run_dir(
    run_dir: Path,
    n_episodes: int = 100,
    seed_base: int = 1_000_000,
    env=None,
    hazards_fn=get_hazards,
    force: bool = False,
    episode_len: int | None = None,
    budget: float | None = None,
) -> dict:
    """Einen fertigen Lauf bewerten, die drei `eval_*`-Dateien in den Laufordner schreiben und die Zusammenfassung liefern.

    Passt eine vorhandene Bewertung zu `n_episodes`, `seed_base` und dem SHA-256 von `model.pt`, wird nichts neu
    gerechnet; sonst (oder mit `force`) wird neu gerechnet und überschrieben. `episode_len` und `budget` sind nur eine
    Kontrolle gegen die Angaben des Laufs. Eine übergebene Umgebung gehört dem Aufrufer, eine selbst geöffnete wird
    geschlossen; `hazards_fn` ist für Tests mit einer eigenen Umgebung gedacht.
    """
    run_dir = Path(run_dir)
    train_summary = _training_summary(run_dir)
    env_cfg = env_cfg_for_run(run_dir, episode_len, budget)
    use_budget = _require(train_summary, "use_budget", run_dir)
    if not isinstance(use_budget, bool):
        raise ValueError(f"use_budget in {run_dir / 'summary.json'} muss true oder false sein, ist {use_budget!r}")
    total_steps = int(_require(train_summary, "total_steps", run_dir))
    agent_cfg, hiro_cfg = load_run_configs(run_dir)
    for key, value in (("k", hiro_cfg.k), ("goal_scale", hiro_cfg.goal_scale)):
        if key in train_summary and not math.isclose(float(train_summary[key]), float(value)):
            raise ValueError(f"{key}={train_summary[key]} in summary.json widerspricht hiro_config.json ({key}={value})")
    validate_horizon(env_cfg["episode_len"], hiro_cfg.k)
    if not force:
        stored = find_stored_evaluation(run_dir, n_episodes, seed_base)
        if stored is not None:
            return stored

    owns_env = env is None
    if owns_env:
        env = open_env(env_cfg)
    try:
        agent = HiroAgent(agent_cfg, hiro_cfg, env.observation_space.shape[0], use_budget=use_budget, seed=0)
        # strikt laden: ein Modell zu anderer Konfiguration oder anderem `use_budget` bricht hier mit einem Fehler ab
        agent.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False))
        episodes, decisions = evaluate_policy(
            agent, env, hiro_cfg.k, env_cfg["budget"], env_cfg["episode_len"], n_episodes, seed_base, hazards_fn)
    finally:
        if owns_env:
            env.close()

    summary = {
        "mean_return": float(episodes["ret"].mean()),
        "mean_cost": float(episodes["cost"].mean()),
        "satisfaction_rate": float(episodes["satisfied"].mean()),
        "n_episodes": int(n_episodes),
        "seed_base": int(seed_base),
        "k": hiro_cfg.k,
        "goal_scale": hiro_cfg.goal_scale,
        "use_budget": use_budget,
        "model_total_steps": total_steps,
        "model_sha256": _sha256(run_dir / "model.pt"),
        "episode_len": env_cfg["episode_len"],
        "budget": env_cfg["budget"],
        "env_id": env_cfg["env_id"],
    }
    text = json.dumps(summary, indent=2, allow_nan=False)  # vor dem Schreiben: nicht endliche Mittel brechen ab
    # Die Zusammenfassung zuerst entfernen und zuletzt schreiben: bricht der Lauf dazwischen ab, bleibt keine alte
    # Zusammenfassung neben neuen Tabellen stehen.
    (run_dir / SUMMARY_FILE).unlink(missing_ok=True)
    episodes.to_csv(run_dir / EPISODES_FILE, index=False)
    decisions.to_csv(run_dir / DECISIONS_FILE, index=False)
    (run_dir / SUMMARY_FILE).write_text(text, encoding="utf-8")
    return summary
