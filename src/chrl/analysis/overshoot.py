"""Kennzahl `overshoot` einer Bewertung: mittlere Überschreitung des Kostenbudgets je Episode.

Beim Überschreitungssignal (`cost_signal=overshoot`) zählen nur Kosten über dem Budget. `overshoot` misst dasselbe in der
Bewertung: das Mittel von `max(0, cost - budget)` über die Episoden aus `eval_episodes.csv`. Der Aufrufer
(`chrl.analysis.sweep_tables.load_sweep`) liest die Datei erst, nachdem Zeilenzahl und SHA-256 gegen `eval_summary.json`
geprüft sind.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd


def episode_overshoot(episodes_csv: Path, budget: float) -> float:
    """Mittel von `max(0, cost - budget)` über die Episoden in `episodes_csv` (Spalte `cost`).

    Fehler (`ValueError`): `budget` nicht endlich oder negativ, Spalte `cost` fehlt, keine Episode, ein Kostenwert ist
    keine endliche Zahl. Eine fehlende Datei ist ein `FileNotFoundError`.
    """
    if isinstance(budget, bool) or not isinstance(budget, (int, float, np.number)) or not math.isfinite(budget) or budget < 0:
        raise ValueError(f"budget muss eine endliche Zahl >= 0 sein: {budget!r}")
    table = pd.read_csv(episodes_csv)
    if "cost" not in table.columns:
        raise ValueError(f"{episodes_csv}: Spalte cost fehlt (Spalten: {', '.join(map(str, table.columns))})")
    if table.empty:
        raise ValueError(f"{episodes_csv}: keine Episoden")
    costs = pd.to_numeric(table["cost"], errors="coerce").to_numpy(dtype=float)
    if np.isnan(costs).any() and table["cost"].isna().sum() < np.isnan(costs).sum():
        raise ValueError(f"{episodes_csv}: cost enthält einen Wert, der keine Zahl ist")
    if not np.isfinite(costs).all():
        raise ValueError(f"{episodes_csv}: cost enthält Werte, die nicht endlich sind")
    return float(np.maximum(0.0, costs - budget).mean())
