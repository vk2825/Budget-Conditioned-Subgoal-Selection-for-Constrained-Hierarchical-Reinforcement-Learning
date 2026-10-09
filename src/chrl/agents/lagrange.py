"""Lagrange-Multiplikator und das Kostenfenster, aus dem er seinen Schätzwert bezieht (wie OmniSafe 0.5.0)."""
import math
from collections import deque

import torch


class LagrangeMultiplier:
    """λ wird per Adam auf −λ·(Jc − Grenze) aktualisiert und bleibt ≥ 0."""

    def __init__(self, init: float, lr: float):
        self._param = torch.nn.Parameter(torch.tensor(max(init, 0.0), dtype=torch.float32))
        self._optimizer = torch.optim.Adam([self._param], lr=lr)

    @property
    def value(self) -> float:
        return float(self._param.item())

    def update(self, episode_cost: float, limit: float) -> None:
        if not math.isfinite(episode_cost):
            raise ValueError(f"Episodenkosten für das Multiplikator-Update sind nicht endlich: {episode_cost!r}")
        self._optimizer.zero_grad()
        loss = -self._param * (episode_cost - limit)
        loss.backward()
        self._optimizer.step()
        self._param.data.clamp_(min=0.0)


class CostWindow:
    """Mittel der letzten `maxlen` abgeschlossenen Trainingsepisoden (OmniSafe: `window_length=50`)."""

    def __init__(self, maxlen: int = 50):
        self._costs: deque[float] = deque(maxlen=maxlen)

    def add(self, cost: float) -> None:
        self._costs.append(float(cost))

    def mean(self) -> float | None:
        """`None`, solange noch keine Episode abgeschlossen ist."""
        return sum(self._costs) / len(self._costs) if self._costs else None
