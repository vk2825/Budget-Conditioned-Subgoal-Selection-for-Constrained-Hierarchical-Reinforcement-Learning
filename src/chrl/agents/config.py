"""Hyperparameter des SAC-Lagrangian-Lerners als unveränderliches Objekt.

Die Standardwerte in `configs/agent_sac_lag.yaml` folgen OmniSafes SACLag für `SafetyPointGoal1-v0`, damit die
Validierung gegen die Pilotläufe aussagekräftig ist.
"""
from dataclasses import dataclass, fields
from pathlib import Path

from chrl.config import load_config


@dataclass(frozen=True)
class AgentConfig:
    hidden_sizes: tuple[int, ...]
    activation: str
    gamma: float
    polyak: float
    batch_size: int
    buffer_size: int
    start_learning_steps: int
    policy_delay: int
    alpha: float
    actor_lr: float
    critic_lr: float
    max_grad_norm: float
    lambda_init: float
    lambda_lr: float
    warmup_steps: int
    cost_window: int
    steps_per_epoch: int


def load_agent_config(path: Path, overrides: dict | None = None) -> AgentConfig:
    """YAML laden, Overrides mergen und streng prüfen: unbekannte oder fehlende Schlüssel sind Fehler."""
    raw = load_config(path, overrides)
    names = {f.name for f in fields(AgentConfig)}
    unknown = sorted(set(raw) - names)
    missing = sorted(names - set(raw))
    if unknown or missing:
        raise ValueError(f"Agentenkonfiguration {path}: unbekannte Schlüssel {unknown}, fehlende {missing}")
    raw["hidden_sizes"] = tuple(raw["hidden_sizes"])
    return AgentConfig(**raw)
