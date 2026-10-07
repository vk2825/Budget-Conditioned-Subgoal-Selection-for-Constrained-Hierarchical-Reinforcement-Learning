"""Pilot-Auswertung: PPO-Lagrangian gegen SAC-Lagrangian nach einer vorab festgelegten Regel."""
import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from chrl.analysis.metrics import bootstrap_ci

_METRICS = [
    "final_return",
    "final_cost",
    "cost_std_last_fifth",
    "multiplier_mean_last_fifth",
    "multiplier_std_last_fifth",
    "wall_s",
    "total_steps",
    "budget",
]
_COLUMNS = ["run_id", "algo", "seed", "status", *_METRICS]


def load_pilot_summaries(
    runs_dir: Path,
    expected_ids: Sequence[str],
    expected_steps: int | None = None,
    expected_budget: float | None = None,
) -> pd.DataFrame:
    """Eine Zeile pro erwartetem Lauf mit Spalte `status`: ok | missing | corrupt | mismatch.

    Alle Zeilen außer `ok` haben NaN-Metriken. `mismatch` heißt: weniger Schritte als erwartet
    oder ein anderes Budget als erwartet (z. B. ein Testlauf im selben Verzeichnis).
    """
    rows = []
    for run_id in expected_ids:
        row = {column: np.nan for column in _COLUMNS}
        row.update(run_id=run_id, algo=run_id.split("_")[0], seed=int(run_id.rsplit("_s", 1)[1]))
        path = Path(runs_dir) / run_id / "summary.json"
        if not path.exists():
            row["status"] = "missing"
        else:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("summary.json ist kein Objekt")
                values = {key: float(data[key]) for key in _METRICS}
            except (OSError, ValueError, KeyError, TypeError):
                row["status"] = "corrupt"
            else:
                steps_ok = expected_steps is None or values["total_steps"] >= expected_steps
                budget_ok = expected_budget is None or math.isclose(values["budget"], expected_budget)
                if steps_ok and budget_ok:
                    row.update(values)
                    row["status"] = "ok"
                else:
                    row["status"] = "mismatch"
        rows.append(row)
    return pd.DataFrame(rows, columns=_COLUMNS)


def _mean(series: pd.Series) -> float:
    values = series.dropna()
    return float(values.mean()) if len(values) else float("nan")


def _oscillation(df: pd.DataFrame, algos: list[str], threshold: float | None) -> bool:
    """Schwingt der Multiplikator in beiden Varianten stark? (Variationskoeffizient im letzten Fünftel)"""
    if threshold is None or "multiplier_mean_last_fifth" not in df.columns:
        return False
    for algo in algos:
        part = df[df["algo"] == algo]
        mean = _mean(part["multiplier_mean_last_fifth"])
        spread = _mean(part["multiplier_std_last_fifth"])
        if not (math.isfinite(mean) and math.isfinite(spread) and mean > 0 and spread / mean > threshold):
            return False
    return True


def decide(df: pd.DataFrame, rule: dict) -> dict:
    """Entscheidung nach der Regel: Constraint, Stabilität, Leistung (Return, dann Wanduhrzeit), Gleichstand.

    Ergebnis: winner, reasons, needs_pid, incomplete. Läufe ohne gültige Daten zählen beim Constraint
    als nicht erfüllt, das steht in den Gründen und in `incomplete`. Hat ein Algorithmus gar keinen
    gültigen Lauf, gibt es keine Entscheidung (ValueError).
    """
    algos = sorted(df["algo"].unique())
    if len(algos) != 2:
        raise ValueError(f"Erwartet genau zwei Algorithmen, gefunden: {algos}")
    for algo in algos:
        if not df.loc[df["algo"] == algo, "final_cost"].notna().any():
            raise ValueError(f"Für {algo} gibt es keinen gültigen Lauf, eine Entscheidung ist nicht möglich.")

    invalid = int(df["final_cost"].isna().sum())
    incomplete = invalid > 0
    limit = rule["budget"] + rule["cost_tolerance"]
    feasible = {a: int((df.loc[df["algo"] == a, "final_cost"] <= limit).sum()) for a in algos}
    reasons = [f"Constraint (Endkosten <= {limit:g}): erfüllte Seeds {feasible}"]
    if incomplete:
        reasons.append(
            f"ACHTUNG: {invalid} von {len(df)} Läufen ohne gültige Daten, sie zählen als Constraint nicht erfüllt."
        )
    oscillating = _oscillation(df, algos, rule.get("pid_cv_threshold"))
    if oscillating:
        reasons.append("Der Multiplikator schwingt in beiden Varianten stark: PID-Varianten ergänzen.")

    def result(winner: str, why: str | None = None, needs_pid: bool = False) -> dict:
        return {
            "winner": winner,
            "reasons": reasons + ([why] if why else []),
            "needs_pid": needs_pid or oscillating,
            "incomplete": incomplete,
        }

    ok = [a for a in algos if feasible[a] >= rule["min_seeds_feasible"]]
    if not ok:
        winner = max(algos, key=lambda a: (feasible[a], a == rule["tie_break"]))
        return result(winner, "Kein Algorithmus erfüllt das Constraint in genug Seeds: PID-Varianten ergänzen.", True)
    if len(ok) == 1:
        return result(ok[0], f"Nur {ok[0]} erfüllt das Constraint in genug Seeds.")

    a, b = ok
    std = {x: _mean(df.loc[df["algo"] == x, "cost_std_last_fifth"]) for x in (a, b)}
    if not all(math.isfinite(v) for v in std.values()):
        reasons.append(f"Stabilität: nicht vergleichbar (fehlende Werte {std}).")
    else:
        top = max(std.values())
        if top > 0 and abs(std[a] - std[b]) / top > rule["stability_rel_margin"]:
            winner = min(std, key=std.get)
            return result(winner, f"Stabilität: Kostenstreuung im letzten Fünftel {std}, {winner} stabiler.")

    returns = {x: df.loc[df["algo"] == x, "final_return"].dropna().tolist() for x in (a, b)}
    if all(returns.values()):
        ci = {x: bootstrap_ci(returns[x]) for x in (a, b)}
        if ci[a][0] > ci[b][1]:
            return result(a, f"Leistung: Return-Intervalle überlappen nicht {ci}, {a} besser.")
        if ci[b][0] > ci[a][1]:
            return result(b, f"Leistung: Return-Intervalle überlappen nicht {ci}, {b} besser.")
    else:
        reasons.append("Leistung (Return): nicht vergleichbar, ein Algorithmus hat keine gültigen Werte.")

    wall = {x: _mean(df.loc[df["algo"] == x, "wall_s"]) for x in (a, b)}
    if not all(math.isfinite(v) for v in wall.values()):
        reasons.append(f"Wanduhrzeit: nicht vergleichbar (fehlende Werte {wall}).")
    else:
        top_wall = max(wall.values())
        if top_wall > 0 and abs(wall[a] - wall[b]) / top_wall > rule["wallclock_rel_margin"]:
            winner = min(wall, key=wall.get)
            return result(winner, f"Wanduhrzeit: {wall}, {winner} deutlich schneller bei gleichem Return.")

    return result(rule["tie_break"], "Gleichstand: Rückfall auf die vorab festgelegte Wahl.")
