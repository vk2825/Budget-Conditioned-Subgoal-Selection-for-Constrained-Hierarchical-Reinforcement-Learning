"""Subziele im Agenten-Koordinatensystem: Skalierung, Low-Level-Beobachtung und intrinsischer Reward (wie HIRO)."""
import numpy as np


def scale_goal(action: np.ndarray, radius: float) -> np.ndarray:
    """Aktion in (-1, 1)^2 zu einem Offset (dx, dy) machen, radial auf Länge höchstens `radius` begrenzt."""
    action = np.asarray(action, dtype=float)
    if not np.isfinite(action).all():  # nan <= radius ist falsch und würde sonst still durchgereicht
        raise ValueError(f"Subziel-Aktion ist nicht endlich: {action}")
    offset = radius * action
    norm = float(np.linalg.norm(offset))
    return offset if norm <= radius else offset * (radius / norm)


def low_obs(obs: np.ndarray, goal_ego: np.ndarray) -> np.ndarray:
    """Beobachtung des Low-Levels: Umgebungsbeobachtung und das Rest-Subziel dahinter."""
    return np.concatenate([np.asarray(obs, dtype=float), np.asarray(goal_ego, dtype=float)])


def intrinsic_reward(goal_ego_next: np.ndarray) -> float:
    """HIRO: Das Low-Level wird für die Verkleinerung des Rest-Offsets belohnt, r = −‖g‖₂."""
    return -float(np.linalg.norm(goal_ego_next))
