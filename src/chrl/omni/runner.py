"""OmniSafe-Läufe: Konfiguration bauen und den Verlauf zusammenfassen.

Dieses Modul importiert OmniSafe bewusst nicht, damit es ohne die optionale Gruppe `reference` testbar bleibt.
"""
import math
from pathlib import Path

import pandas as pd

from chrl.launch.matrix import RunSpec

# OmniSafes Off-Policy-Algorithmen aktualisieren den Lagrange-Multiplikator erst nach `warmup_epochs`
# (Standard 100 Epochen à 2000 Schritte). Bei anderer Epochengröße muss der Warm-up umgerechnet werden,
# sonst endet er nie (z. B. 50 Epochen à 20000 Schritte) und das Constraint bleibt wirkungslos.
OMNISAFE_WARMUP_STEPS = 100 * 2000
_OFF_POLICY_PREFIXES = ("SAC", "TD3", "DDPG")


def warmup_epochs_for(algo: str, steps_per_epoch: int) -> int | None:
    """Warm-up in Epochen mit gleich vielen Schritten wie OmniSafes Standard, `None` für On-Policy."""
    if not algo.startswith(_OFF_POLICY_PREFIXES):
        return None
    return max(1, round(OMNISAFE_WARMUP_STEPS / steps_per_epoch))


def pilot_fingerprint(spec: RunSpec, steps: int, steps_per_epoch: int, lambda_lr: float | None = None) -> str:
    """Parameter, an denen der Launcher erkennt, ob ein fertiger Lauf noch gilt."""
    fp = f"steps={steps};epoch={steps_per_epoch};budget={spec.budget:g};T={spec.episode_len}"
    warmup = warmup_epochs_for(spec.system, steps_per_epoch)
    if warmup is not None:
        fp += f";warmup={warmup}"
    if lambda_lr is not None:
        fp += f";lambda_lr={lambda_lr:g}"
    return fp


def build_omnisafe_cfgs(
    spec: RunSpec,
    cfg: dict,
    run_dir: Path,
    total_steps: int,
    algo_overrides: dict | None = None,
    lagrange_overrides: dict | None = None,
) -> dict:
    """`custom_cfgs` für `omnisafe.Agent`. Ohne Overrides gelten OmniSafes Standardwerte."""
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
        "lagrange_cfgs": {"cost_limit": spec.budget, **(lagrange_overrides or {})},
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
    k = max(2, len(df) // 5)  # mindestens zwei Zeilen, sonst ist die Streuung nicht definiert
    tail = df.tail(k)
    total_steps = float(df["TotalEnvSteps"].iloc[-1])
    wall_s = float(df["Time/Total"].iloc[-1])
    summary = {
        "final_return": float(tail["Metrics/EpRet"].mean()),
        "final_cost": float(tail["Metrics/EpCost"].mean()),
        "cost_std_last_fifth": float(tail["Metrics/EpCost"].std(ddof=1)),
        "multiplier_mean_last_fifth": float(tail["Metrics/LagrangeMultiplier"].mean()),
        "multiplier_std_last_fifth": float(tail["Metrics/LagrangeMultiplier"].std(ddof=1)),
        "steps_per_s": total_steps / wall_s if wall_s > 0 else float("nan"),
        "wall_s": wall_s,
        "total_steps": int(total_steps),
        "budget": budget,
    }
    if "Metrics/EpOvershoot" in df.columns:  # nur im Modus cost_signal=overshoot
        summary["final_overshoot"] = float(tail["Metrics/EpOvershoot"].mean())
    return summary


_FINITE_KEYS = (
    "final_return",
    "final_cost",
    "cost_std_last_fifth",
    "multiplier_mean_last_fifth",
    "multiplier_std_last_fifth",
    "steps_per_s",
    "wall_s",
)


def validate_summary(summary: dict, expected_steps: int) -> list[str]:
    """Gründe, warum eine Zusammenfassung nicht als gültiger Lauf zählt (leere Liste = gültig)."""
    problems = []
    for key in _FINITE_KEYS:
        try:
            ok = math.isfinite(float(summary[key]))
        except (KeyError, TypeError, ValueError):
            ok = False
        if not ok:
            problems.append(f"{key} ist nicht endlich oder fehlt ({summary.get(key)!r})")
    if "final_overshoot" in summary:  # nur im Modus cost_signal=overshoot vorhanden
        try:
            ok = math.isfinite(float(summary["final_overshoot"]))
        except (TypeError, ValueError):
            ok = False
        if not ok:
            problems.append(f"final_overshoot ist nicht endlich ({summary['final_overshoot']!r})")
    if summary.get("total_steps", 0) < expected_steps:
        problems.append(f"nur {summary.get('total_steps')} von {expected_steps} Schritten trainiert")
    return problems
