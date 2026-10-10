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


# Wertebereiche: (Untergrenze, Untergrenze gilt selbst, Obergrenze)
_RANGES = {
    "gamma": (0.0, False, 1.0), "polyak": (0.0, False, 1.0), "actor_lr": (0.0, False, None),
    "critic_lr": (0.0, False, None), "max_grad_norm": (0.0, False, None), "alpha": (0.0, True, None),
    "lambda_init": (0.0, True, None), "lambda_lr": (0.0, True, None), "batch_size": (1, True, None),
    "buffer_size": (1, True, None), "policy_delay": (1, True, None), "cost_window": (1, True, None),
    "steps_per_epoch": (1, True, None), "start_learning_steps": (0, True, None), "warmup_steps": (0, True, None),
}


def _coerce(name: str, value, kind):
    """Zahl aus YAML oder Kommandozeile: PyYAML liest `2e-6` ohne Punkt als Text, das wäre sonst ein später Absturz."""
    if kind is str:
        return str(value)
    try:
        number = float(value)
        if kind is int:
            if isinstance(value, bool) or number != int(number):
                raise ValueError("keine ganze Zahl")
            return int(number)
        return number
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Agentenkonfiguration: {name}={value!r} ist nicht als {kind.__name__} lesbar ({error})") from None


def load_agent_config(path: Path, overrides: dict | None = None) -> AgentConfig:
    """YAML laden, Overrides mergen und streng prüfen: Schlüssel, Typen und Wertebereiche."""
    raw = load_config(path, overrides)
    kinds = {f.name: f.type for f in fields(AgentConfig)}
    unknown = sorted(set(raw) - set(kinds))
    missing = sorted(set(kinds) - set(raw))
    if unknown or missing:
        raise ValueError(f"Agentenkonfiguration {path}: unbekannte Schlüssel {unknown}, fehlende {missing}")
    values = {}
    for name, kind in kinds.items():
        if name == "hidden_sizes":
            values[name] = tuple(_coerce(name, size, int) for size in raw[name])
        else:
            values[name] = _coerce(name, raw[name], kind)
    for name, (low, low_inclusive, high) in _RANGES.items():
        value = values[name]
        if value < low or (value == low and not low_inclusive) or (high is not None and value > high):
            raise ValueError(f"Agentenkonfiguration: {name}={value} liegt außerhalb des erlaubten Bereichs")
    return AgentConfig(**values)
