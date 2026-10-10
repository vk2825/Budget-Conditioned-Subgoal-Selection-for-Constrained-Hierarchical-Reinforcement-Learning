"""Netze des SAC-Agenten, gleich aufgebaut wie in OmniSafe 0.5.0 (`gaussian_sac_actor`, `q_critic`)."""
import contextlib
import math
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh}
_LOG_STD_MIN, _LOG_STD_MAX = -20.0, 2.0
_ACTION_CLIP = 1.0 - 1e-6  # vor atanh, sonst wird die Log-Wahrscheinlichkeit unendlich


def mlp(sizes: Sequence[int], activation: str = "relu", seed: int | None = None) -> nn.Sequential:
    """Vollständig verbundenes Netz, Aktivierung nach jeder Schicht außer der letzten, Kaiming-uniform-Gewichte.

    Mit `seed` zieht jede Schicht aus einem eigenen Zufallsstrom, der nur von Seed und Schichtposition abhängt, und der
    globale Zustand bleibt unberührt. So starten zwei Netze, die sich nur in der Eingabebreite unterscheiden (Baseline
    gegen CHRL), in allen späteren Schichten identisch. Ohne `seed` zieht das Netz aus dem globalen Strom.
    """
    layers: list[nn.Module] = []
    with torch.random.fork_rng(devices=[]) if seed is not None else contextlib.nullcontext():
        for i in range(len(sizes) - 1):
            layer = nn.Linear(sizes[i], sizes[i + 1])
            if seed is None:
                nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
            else:
                generator = torch.Generator().manual_seed(int(np.random.SeedSequence([seed, i]).generate_state(1)[0]))
                bound = 1 / math.sqrt(sizes[i])
                nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5), generator=generator)
                nn.init.uniform_(layer.bias, -bound, bound, generator=generator)
            layers.append(layer)
            if i < len(sizes) - 2:
                layers.append(_ACTIVATIONS[activation]())
    return nn.Sequential(*layers)


class GaussianActor(nn.Module):
    """Gauß-Policy mit Tanh-Begrenzung; ein Netz liefert Mittelwert und log_std."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: Sequence[int], activation: str = "relu", seed: int | None = None):
        super().__init__()
        self.net = mlp([obs_dim, *hidden, 2 * act_dim], activation, seed)

    def _dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        mean, log_std = self.net(obs).chunk(2, dim=-1)
        return torch.distributions.Normal(mean, log_std.clamp(_LOG_STD_MIN, _LOG_STD_MAX).exp())

    @staticmethod
    def _logp(dist: torch.distributions.Normal, raw: torch.Tensor) -> torch.Tensor:
        # Dichte vor Tanh minus Korrektur log(1 - tanh(raw)^2), numerisch stabile Form wie in OmniSafe
        correction = 2 * (math.log(2.0) - raw - F.softplus(-2 * raw))
        return (dist.log_prob(raw) - correction).sum(dim=-1)

    def sample(
        self, obs: torch.Tensor, deterministic: bool = False, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Aktion in (-1, 1) und ihre Log-Wahrscheinlichkeit (Summe über die Aktionsdimensionen).

        Mit `generator` zieht der Agent aus seinem eigenen Zufallsstrom, der globale Zustand bleibt unberührt.
        """
        dist = self._dist(obs)
        if deterministic:
            raw = dist.mean
        else:
            raw = dist.mean + dist.stddev * torch.randn(dist.mean.shape, generator=generator)
        return torch.tanh(raw), self._logp(dist, raw)

    def log_prob(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Log-Wahrscheinlichkeit einer gespeicherten Aktion unter der aktuellen Policy."""
        raw = torch.atanh(action.clamp(-_ACTION_CLIP, _ACTION_CLIP))
        return self._logp(self._dist(obs), raw)


class QNet(nn.Module):
    """Q(s, a): Beobachtung und Aktion werden aneinandergehängt."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: Sequence[int], activation: str = "relu", seed: int | None = None):
        super().__init__()
        self.net = mlp([obs_dim + act_dim, *hidden, 1], activation, seed)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, act], dim=-1)).squeeze(-1)
