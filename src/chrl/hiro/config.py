"""Einstellungen der Hierarchie (Subziel-Intervall, Zielbereich, Relabeling)."""
from dataclasses import dataclass, fields
from pathlib import Path

from chrl.agents.config import coerce
from chrl.config import load_config

_RANGES = {
    "k": (1, True), "goal_scale": (0.0, False), "relabel_candidates": (0, True), "relabel_std": (0.0, False),
}


@dataclass(frozen=True)
class HiroConfig:
    k: int  # Subziel-Intervall in Umgebungsschritten
    goal_scale: float  # halbe Kantenlänge des quadratischen Zielbereichs [-scale, scale]^2 für den Offset (dx, dy)
    relabel_candidates: int  # zufällige Kandidaten der Off-Policy-Correction (zusätzlich zu ursprünglichem und erreichtem Ziel)
    relabel_std: float  # Streuung der zufälligen Kandidaten um das erreichte Ziel


def load_hiro_config(path: Path, overrides: dict | None = None) -> HiroConfig:
    """YAML laden, Overrides mergen und streng prüfen: Schlüssel, Typen und Wertebereiche."""
    raw = load_config(path, overrides)
    kinds = {f.name: f.type for f in fields(HiroConfig)}
    unknown, missing = sorted(set(raw) - set(kinds)), sorted(set(kinds) - set(raw))
    if unknown or missing:
        raise ValueError(f"Hierarchie-Konfiguration {path}: unbekannte Schlüssel {unknown}, fehlende {missing}")
    values = {name: coerce(name, raw[name], kind) for name, kind in kinds.items()}
    for name, (low, inclusive) in _RANGES.items():
        if values[name] < low or (values[name] == low and not inclusive):
            raise ValueError(f"Hierarchie-Konfiguration: {name}={values[name]} liegt außerhalb des erlaubten Bereichs")
    return HiroConfig(**values)
