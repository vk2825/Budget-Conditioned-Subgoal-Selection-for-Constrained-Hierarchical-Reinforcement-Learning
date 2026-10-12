"""Einstellungen der Hierarchie (Subziel-Intervall, Zielbereich, Relabeling)."""
import math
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
    # Untergrenze für b_t / B in der High-Level-Eingabe (CHRL). None = keine Grenze (bisheriges Verhalten). Sie begrenzt nur die
    # Eingabe des Netzes; die Auswertung (RQ3) nutzt weiter das echte Restbudget der Umgebung. Fehlt der Schlüssel (ältere
    # Konfigurationen, ältere hiro_config.json), gilt None.
    budget_floor: float | None = None


_OPTIONAL = ("budget_floor",)


def _read_floor(value) -> float | None:
    if value is None:
        return None
    floor = coerce("budget_floor", value, float)
    if not math.isfinite(floor) or floor > 0:
        raise ValueError(f"Hierarchie-Konfiguration: budget_floor={floor} muss eine endliche Zahl <= 0 sein (oder fehlen)")
    return floor


def load_hiro_config(path: Path, overrides: dict | None = None) -> HiroConfig:
    """YAML laden, Overrides mergen und streng prüfen: Schlüssel, Typen und Wertebereiche."""
    raw = load_config(path, overrides)
    kinds = {f.name: f.type for f in fields(HiroConfig) if f.name not in _OPTIONAL}
    unknown, missing = sorted(set(raw) - set(kinds) - set(_OPTIONAL)), sorted(set(kinds) - set(raw))
    if unknown or missing:
        raise ValueError(f"Hierarchie-Konfiguration {path}: unbekannte Schlüssel {unknown}, fehlende {missing}")
    values = {name: coerce(name, raw[name], kind) for name, kind in kinds.items()}
    for name, (low, inclusive) in _RANGES.items():
        if values[name] < low or (values[name] == low and not inclusive):
            raise ValueError(f"Hierarchie-Konfiguration: {name}={values[name]} liegt außerhalb des erlaubten Bereichs")
    return HiroConfig(**values, budget_floor=_read_floor(raw.get("budget_floor")))
