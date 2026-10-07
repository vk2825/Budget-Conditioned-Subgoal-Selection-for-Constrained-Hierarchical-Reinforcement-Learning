"""Koordinaten zwischen Agenten- und Weltsystem und die Fortschreibung des Subziels (wie in HIRO).

Alle Umrechnungen laufen über Rotationsmatrizen, nie über Winkeldifferenzen, damit der Sprung
bei ±π der Blickrichtung keine Rolle spielt.
"""
import numpy as np


def _rotation(heading: float) -> np.ndarray:
    c, s = np.cos(heading), np.sin(heading)
    return np.array([[c, -s], [s, c]])


def ego_to_world(v_ego: np.ndarray, heading: float) -> np.ndarray:
    """Vektor aus dem Agenten-Koordinatensystem in Weltrichtung drehen."""
    return _rotation(heading) @ np.asarray(v_ego, dtype=float)


def world_to_ego(v_world: np.ndarray, heading: float) -> np.ndarray:
    """Vektor aus Weltrichtung in das Agenten-Koordinatensystem drehen."""
    return _rotation(heading).T @ np.asarray(v_world, dtype=float)


def update_goal(
    goal_ego: np.ndarray,
    pos_prev: np.ndarray,
    heading_prev: float,
    pos_now: np.ndarray,
    heading_now: float,
) -> np.ndarray:
    """Subziel nach einem Schritt fortschreiben: Weltziel bleibt fest, der Offset wird neu ausgedrückt."""
    goal_world = np.asarray(pos_prev, dtype=float) + ego_to_world(goal_ego, heading_prev)
    return world_to_ego(goal_world - np.asarray(pos_now, dtype=float), heading_now)
