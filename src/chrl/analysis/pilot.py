"""Pilot-Auswertung: PPO-Lagrangian gegen SAC-Lagrangian nach einer vorab festgelegten Regel."""
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from chrl.analysis.metrics import bootstrap_ci

_COLUMNS = [
    "run_id",
    "algo",
    "seed",
    "final_return",
    "final_cost",
    "cost_std_last_fifth",
    "multiplier_std_last_fifth",
    "wall_s",
]


def load_pilot_summaries(runs_dir: Path, expected_ids: Sequence[str]) -> pd.DataFrame:
    """Eine Zeile pro erwartetem Lauf. Fehlende oder kaputte `summary.json` ergeben eine NaN-Zeile."""
    rows = []
    for run_id in expected_ids:
        row = {column: np.nan for column in _COLUMNS}
        row.update(run_id=run_id, algo=run_id.split("_")[0], seed=int(run_id.rsplit("_s", 1)[1]))
        path = Path(runs_dir) / run_id / "summary.json"
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                data = {}
            row.update({key: data[key] for key in _COLUMNS if key in data})
        rows.append(row)
    return pd.DataFrame(rows, columns=_COLUMNS)


def _mean(series: pd.Series) -> float:
    values = series.dropna()
    return float(values.mean()) if len(values) else float("nan")


def decide(df: pd.DataFrame, rule: dict) -> dict:
    """Entscheidung nach der Regel: Constraint, Stabilität, Leistung (Return, dann Wanduhrzeit), Gleichstand."""
    algos = sorted(df["algo"].unique())
    if len(algos) != 2:
        raise ValueError(f"Erwartet genau zwei Algorithmen, gefunden: {algos}")

    limit = rule["budget"] + rule["cost_tolerance"]
    feasible = {a: int((df.loc[df["algo"] == a, "final_cost"] <= limit).sum()) for a in algos}
    reasons = [f"Constraint (Endkosten <= {limit:g}): erfüllte Seeds {feasible}"]

    ok = [a for a in algos if feasible[a] >= rule["min_seeds_feasible"]]
    if not ok:
        winner = max(algos, key=lambda a: (feasible[a], a == rule["tie_break"]))
        reasons.append("Kein Algorithmus erfüllt das Constraint in genug Seeds: PID-Varianten ergänzen.")
        return {"winner": winner, "reasons": reasons, "needs_pid": True}
    if len(ok) == 1:
        reasons.append(f"Nur {ok[0]} erfüllt das Constraint in genug Seeds.")
        return {"winner": ok[0], "reasons": reasons, "needs_pid": False}

    a, b = ok

    def result(winner: str, why: str) -> dict:
        return {"winner": winner, "reasons": reasons + [why], "needs_pid": False}

    std = {x: _mean(df.loc[df["algo"] == x, "cost_std_last_fifth"]) for x in (a, b)}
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

    wall = {x: _mean(df.loc[df["algo"] == x, "wall_s"]) for x in (a, b)}
    top_wall = max(wall.values())
    if top_wall > 0 and abs(wall[a] - wall[b]) / top_wall > rule["wallclock_rel_margin"]:
        winner = min(wall, key=wall.get)
        return result(winner, f"Wanduhrzeit: {wall}, {winner} deutlich schneller bei gleichem Return.")

    return result(rule["tie_break"], "Gleichstand: Rückfall auf die vorab festgelegte Wahl.")
