"""Subziele im Agenten-Koordinatensystem: Skalierung, Low-Level-Beobachtung und intrinsischer Reward (wie HIRO)."""
import numpy as np


def clip_goal(offset: np.ndarray, scale: float) -> np.ndarray:
    """Offsets (letzte Achse = (dx, dy), beliebig viele davor) je Achse auf [-scale, scale] begrenzen."""
    return np.clip(np.asarray(offset, dtype=float), -scale, scale)


def scale_goal(action: np.ndarray, scale: float) -> np.ndarray:
    """Aktion in (-1, 1)^2 zu einem Offset (dx, dy) im Quadrat [-scale, scale]^2 machen.

    Je Achse skaliert wie im Original-HIRO. Das Ziel ist damit genau die Aktion mal `scale`: Es wird nichts
    abgeschnitten, Actor, Critic und Puffer sehen dieselbe Aktion.
    """
    action = np.asarray(action, dtype=float)
    if not np.isfinite(action).all():
        raise ValueError(f"Subziel-Aktion ist nicht endlich: {action}")
    return clip_goal(scale * action, scale)


def low_obs(obs: np.ndarray, goal_ego: np.ndarray) -> np.ndarray:
    """Beobachtung des Low-Levels: Umgebungsbeobachtung und das Rest-Subziel dahinter."""
    return np.concatenate([np.asarray(obs, dtype=float), np.asarray(goal_ego, dtype=float)])


def intrinsic_reward(goal_ego_next: np.ndarray) -> float:
    """HIRO: Das Low-Level wird für die Verkleinerung des Rest-Offsets belohnt, r = −‖g‖₂."""
    return -float(np.linalg.norm(goal_ego_next))
