"""OmniSafe-Läufe: Konfiguration bauen und den Verlauf zusammenfassen.

Dieses Modul importiert OmniSafe bewusst nicht, damit es ohne die optionale Gruppe `reference` testbar bleibt.
"""
from pathlib import Path

import pandas as pd

from chrl.launch.matrix import RunSpec


def build_omnisafe_cfgs(
    spec: RunSpec,
    cfg: dict,
    run_dir: Path,
    total_steps: int,
    algo_overrides: dict | None = None,
) -> dict:
    """`custom_cfgs` für `omnisafe.Agent`. Ohne `algo_overrides` gelten OmniSafes Standardwerte."""
    wandb = cfg.get("wandb", {})
    cfgs = {
        "seed": spec.seed,
        "train_cfgs": {
            "device": cfg["device"],
            "torch_threads": cfg["torch_threads"],
            "total_steps": total_steps,
            "vector_env_nums": 1,
            "parallel": 1,
        },
        "lagrange_cfgs": {"cost_limit": spec.budget},
        "logger_cfgs": {
            "use_wandb": bool(wandb.get("enabled", False)),
            "wandb_project": wandb.get("project", "bachelor"),
            "use_tensorboard": False,
            "log_dir": str(run_dir),
        },
    }
    if algo_overrides:
        cfgs["algo_cfgs"] = dict(algo_overrides)
    return cfgs


def summarize_progress(progress_csv: Path, budget: float) -> dict:
    """Kennzahlen aus OmniSafes `progress.csv` (Trainingsmetriken, NaN-Zeilen werden ignoriert)."""
    df = pd.read_csv(progress_csv)
    k = max(1, len(df) // 5)
    tail = df.tail(k)
    total_steps = float(df["TotalEnvSteps"].iloc[-1])
    wall_s = float(df["Time/Total"].iloc[-1])
    return {
        "final_return": float(tail["Metrics/EpRet"].mean()),
        "final_cost": float(tail["Metrics/EpCost"].mean()),
        "cost_std_last_fifth": float(tail["Metrics/EpCost"].std(ddof=1)),
        "multiplier_mean_last_fifth": float(tail["Metrics/LagrangeMultiplier"].mean()),
        "multiplier_std_last_fifth": float(tail["Metrics/LagrangeMultiplier"].std(ddof=1)),
        "steps_per_s": total_steps / wall_s,
        "wall_s": wall_s,
        "total_steps": int(total_steps),
        "budget": budget,
    }
