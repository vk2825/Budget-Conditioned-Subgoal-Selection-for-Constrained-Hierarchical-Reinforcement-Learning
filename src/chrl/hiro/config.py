"""Einstellungen der Hierarchie (Subziel-Intervall, Zielbereich, Relabeling)."""
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from chrl.agents.config import coerce
from chrl.config import load_config

_RANGES = {
    "k": (1, True), "goal_scale": (0.0, False), "relabel_candidates": (0, True), "relabel_std": (0.0, False),
}
_COST_SIGNALS = ("expected", "overshoot")
_REWARD_MODES = ("plain", "gated")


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
    # Lernsignal der Kosten im High-Level. "expected": Segmentkosten, Multiplikator gegen das Budget B (bisheriges Verhalten).
    # "overshoot": nur Kosten über dem Budget zählen (Segmentanteil der Episodenüberschreitung max(0, C - B)); der Multiplikator
    # vergleicht die mittlere Episodenüberschreitung mit overshoot_limit_frac * B. Fehlen die Schlüssel, gilt "expected".
    cost_signal: str = "expected"
    overshoot_limit_frac: float | None = None
    # Belohnung des High-Levels. "plain": Summe der Umgebungsbelohnung des Segments (bisheriges Verhalten). "gated": nur die
    # Belohnung der Schritte, nach denen das echte Restbudget der Umgebung noch >= 0 ist. Fehlt der Schlüssel, gilt "plain".
    reward_mode: str = "plain"

    def __post_init__(self):
        if self.reward_mode not in _REWARD_MODES:
            raise ValueError(f"Hierarchie-Konfiguration: reward_mode={self.reward_mode!r} muss eines von {_REWARD_MODES} sein")
        if self.cost_signal not in _COST_SIGNALS:
            raise ValueError(f"Hierarchie-Konfiguration: cost_signal={self.cost_signal!r} muss eines von {_COST_SIGNALS} sein")
        frac = self.overshoot_limit_frac
        if self.cost_signal == "overshoot" and frac is None:
            raise ValueError("Hierarchie-Konfiguration: cost_signal=overshoot braucht overshoot_limit_frac")
        if self.cost_signal == "expected" and frac is not None:
            raise ValueError(
                "Hierarchie-Konfiguration: overshoot_limit_frac ist gesetzt, aber cost_signal ist 'expected' "
                "(fehlt --hiro-set cost_signal=overshoot?)")
        if frac is not None and not (math.isfinite(frac) and frac > 0):
            raise ValueError(f"Hierarchie-Konfiguration: overshoot_limit_frac={frac} muss eine endliche Zahl > 0 sein (oder fehlen)")

    def to_dict(self) -> dict:
        """Wie `dataclasses.asdict`, aber ohne die Schlüssel des Kostensignals und `reward_mode`, solange sie Standardwerte haben.

        Der Fingerabdruck (`config_hash`) und `hiro_config.json` älterer und laufender Läufe bleiben so unverändert.
        """
        data = asdict(self)
        if self.cost_signal == "expected" and self.overshoot_limit_frac is None:
            del data["cost_signal"], data["overshoot_limit_frac"]
        if self.reward_mode == "plain":
            del data["reward_mode"]
        return data


_OPTIONAL = ("budget_floor", "cost_signal", "overshoot_limit_frac", "reward_mode")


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
    frac = raw.get("overshoot_limit_frac")
    return HiroConfig(
        **values, budget_floor=_read_floor(raw.get("budget_floor")),
        cost_signal=coerce("cost_signal", raw.get("cost_signal", "expected"), str),
        overshoot_limit_frac=None if frac is None else coerce("overshoot_limit_frac", frac, float),
        reward_mode=coerce("reward_mode", raw.get("reward_mode", "plain"), str))
