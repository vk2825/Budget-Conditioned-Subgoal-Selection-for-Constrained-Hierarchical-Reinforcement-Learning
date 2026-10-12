"""Test der Untergrenze für b_t/B: CHRL mit gegen ohne Untergrenze (B = 10, 3 Seeds, 500 000 Schritte).

Regel (Protokoll Eintrag 43, vor den Ergebnissen festgelegt; Werte in configs/budget_floor_rule.yaml):
  a) Bricht in der Variante ohne Grenze ein Lauf ab (oder wird ein Wert nicht endlich), in der mit Grenze keiner: Grenze.
  b) Umgekehrt: keine Grenze.
  c) Sonst gilt die Grenze als deutlich schlechter, wenn ihr Return-Mittel um mehr als `sd_factor` Seed-Streuungen niedriger
     oder ihr Kosten-Mittel um mehr als `sd_factor` Seed-Streuungen höher liegt (Streuung = die größere der beiden Gruppen);
     dann keine Grenze. Spiegelbildlich deutlich besser: Grenze.
  d) Alle übrigen Fälle (kein messbarer Unterschied, gemischtes Bild, Fehlschläge in beiden Varianten): Grenze.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

_CRITIC_COLUMNS = ("Hi/CostCriticLoss", "Hi/Loss_reward_critic")


def run_metrics(run_dir: Path, rule: dict) -> dict:
    """Kennzahlen eines Laufs aus `progress.csv`; ein unvollständiger oder nicht endlicher Lauf gilt als `failed`."""
    run_dir = Path(run_dir)
    failed = {"run": run_dir.name, "failed": True, "ret": None, "cost": None,
              "max_cost_critic_loss": None, "max_reward_critic_loss": None}
    if not (run_dir / "summary.json").exists():
        return {**failed, "reason": "summary.json fehlt (Lauf nicht fertig oder fehlgeschlagen)"}
    frame = pd.read_csv(run_dir / "progress.csv")
    if len(frame) < rule["epochs"]:
        return {**failed, "reason": f"nur {len(frame)} von {rule['epochs']} Epochen"}
    numeric = frame.select_dtypes("number")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        return {**failed, "reason": "Werte nicht endlich in progress.csv"}
    window = frame.iloc[rule["first_epoch"]:rule["last_epoch"] + 1]
    return {
        "run": run_dir.name, "failed": False, "reason": None,
        "ret": float(window["Metrics/EpRet"].mean()), "cost": float(window["Metrics/EpCost"].mean()),
        "max_cost_critic_loss": float(frame[_CRITIC_COLUMNS[0]].max()),
        "max_reward_critic_loss": float(frame[_CRITIC_COLUMNS[1]].max()),
    }


def load_variant(directory: Path, rule: dict, expected_runs: int) -> list[dict]:
    """Kennzahlen aller Laufordner einer Variante; die Zahl der Läufe muss `expected_runs` sein."""
    runs = sorted(path for path in Path(directory).iterdir() if path.is_dir() and (path / "progress.csv").exists())
    if len(runs) != expected_runs:
        raise ValueError(f"{directory}: erwartet {expected_runs} Läufe, gefunden {len(runs)}")
    return [run_metrics(path, rule) for path in runs]


def _summary(runs: list[dict]) -> dict:
    ret, cost = np.array([r["ret"] for r in runs]), np.array([r["cost"] for r in runs])
    return {"n": len(runs), "ret_mean": float(ret.mean()), "ret_sd": float(ret.std(ddof=1)),
            "cost_mean": float(cost.mean()), "cost_sd": float(cost.std(ddof=1))}


def _names(runs: list[dict]) -> list:
    return [run.get("run", index) for index, run in enumerate(runs) if run["failed"]]


def decide(free: list[dict], floor: list[dict], rule: dict) -> dict:
    """Entscheidung `floor` (mit Untergrenze) oder `free` (ohne) nach der Regel oben, mit Regelbuchstabe und Begründung."""
    if len(free) < 2 or len(floor) < 2:
        raise ValueError(f"Je Variante mindestens 2 Läufe nötig: ohne Grenze {len(free)}, mit Grenze {len(floor)}")
    base = {"free_failed_runs": _names(free), "floor_failed_runs": _names(floor)}
    free_failed, floor_failed = bool(base["free_failed_runs"]), bool(base["floor_failed_runs"])
    if free_failed and not floor_failed:
        return {**base, "decision": "floor", "rule": "a", "note": "Lauf ohne Grenze fehlgeschlagen, mit Grenze keiner"}
    if floor_failed and not free_failed:
        return {**base, "decision": "free", "rule": "b", "note": "Lauf mit Grenze fehlgeschlagen, ohne Grenze keiner"}
    if free_failed and floor_failed:
        return {**base, "decision": "floor", "rule": "d",
                "note": "beide Varianten haben fehlgeschlagene Läufe: kein Hinweis auf die Grenze, Tie-Break Grenze"}
    a, b = _summary(free), _summary(floor)
    k = rule["sd_factor"]
    sd_ret, sd_cost = max(a["ret_sd"], b["ret_sd"]), max(a["cost_sd"], b["cost_sd"])
    d_ret, d_cost = b["ret_mean"] - a["ret_mean"], b["cost_mean"] - a["cost_mean"]
    worse = d_ret < -k * sd_ret or d_cost > k * sd_cost
    better = d_ret > k * sd_ret or d_cost < -k * sd_cost
    detail = {"free": a, "floor": b, "diff_ret": d_ret, "diff_cost": d_cost, "sd_ret": sd_ret, "sd_cost": sd_cost}
    if worse and not better:
        return {**base, **detail, "decision": "free", "rule": "c", "note": "mit Grenze deutlich schlechter"}
    if better and not worse:
        return {**base, **detail, "decision": "floor", "rule": "c", "note": "mit Grenze deutlich besser"}
    note = "gemischtes Bild (besser und schlechter)" if worse and better else "kein messbarer Unterschied"
    return {**base, **detail, "decision": "floor", "rule": "d", "note": note + ", Tie-Break Grenze"}


def write_result(path: Path, result: dict) -> None:
    """Ergebnis als JSON schreiben (ohne NaN)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
