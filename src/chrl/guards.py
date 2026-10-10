"""Wächter gegen still weitergereichte nicht endliche Werte in langen, unbeaufsichtigten Läufen."""
import numpy as np


def require_finite(where: str, **values) -> None:
    """Bricht mit `FloatingPointError` ab, wenn einer der Werte (Zahl, Tupel oder Array) nicht endlich ist."""
    for name, value in values.items():
        if not np.isfinite(np.asarray(value, dtype=float)).all():
            raise FloatingPointError(f"{where}: {name} ist nicht endlich ({value!r})")
