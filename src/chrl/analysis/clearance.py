"""RQ3: Subziele in Weltkoordinaten und ihr Abstand zum nächsten Hazard."""
import numpy as np

from chrl.envs.frames import ego_to_world


def subgoal_world(pos: np.ndarray, heading: float, goal_ego: np.ndarray) -> np.ndarray:
    """Position eines Subziels (Offset im Agenten-Koordinatensystem) in Weltkoordinaten."""
    return np.asarray(pos, dtype=float) + ego_to_world(goal_ego, heading)


def hazard_clearance(point: np.ndarray, hazard_centers: np.ndarray, radius: float) -> float:
    """Abstand vom Punkt zum Rand des nächsten Hazards, negativ im Inneren, `inf` ohne Hazards."""
    centers = np.asarray(hazard_centers, dtype=float).reshape(-1, 2)
    if len(centers) == 0:
        return float("inf")
    distances = np.linalg.norm(centers - np.asarray(point, dtype=float), axis=1)
    return float(distances.min() - radius)
