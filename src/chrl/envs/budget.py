"""Restbudget b_t = B - Σc und der Schalter, der es in die High-Level-Beobachtung legt."""
import numpy as np


class BudgetTracker:
    """Verfolgt das verbleibende episodische Kostenbudget. Es wird nicht abgeschnitten und kann negativ werden."""

    def __init__(self, budget: float):
        self.budget = float(budget)
        self.remaining = self.budget

    def reset(self) -> None:
        self.remaining = self.budget

    def update(self, cost: float) -> float:
        """Kosten c_t eines Schritts abziehen und das Restbudget zurückgeben."""
        self.remaining -= float(cost)
        return self.remaining


def high_level_obs(obs: np.ndarray, remaining: float, use_budget: bool) -> np.ndarray:
    """Beobachtung des High-Levels. Bei CHRL steht b_t als letzter Eintrag dahinter, bei der Baseline nicht."""
    obs = np.asarray(obs, dtype=float)
    if not use_budget:
        return obs.copy()
    return np.append(obs, float(remaining))
