"""Kennzahlen für RQ1 und RQ2."""
from collections.abc import Sequence

import numpy as np


def constraint_satisfaction_rate(episode_costs: Sequence[float], budget: float) -> float:
    """Anteil der Episoden mit Kosten <= Budget."""
    costs = np.asarray(episode_costs, dtype=float)
    return float(np.mean(costs <= budget))


def mean_cost(episode_costs: Sequence[float]) -> float:
    return float(np.mean(np.asarray(episode_costs, dtype=float)))


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Perzentil-Bootstrap-Intervall des Mittelwerts (1 - alpha)."""
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    low = float(np.percentile(means, 100 * alpha / 2))
    high = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return low, high
