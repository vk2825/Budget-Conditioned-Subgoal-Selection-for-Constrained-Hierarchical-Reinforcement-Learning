"""Handgeschriebenes High-Level für den Steuerbarkeitstest (Plan 7).

Es ersetzt das trainierte High-Level, das Low-Level bleibt unverändert. Der Test fragt, ob Subziele die Kosten überhaupt steuern
können und ob eine vom Restbudget abhängige Wahl etwas bringt, unabhängig davon, ob ein Lerner das findet. Die Regeln sind
bewusst einfach: Ziel der Aufgabe ansteuern und Hazards mit fester oder budgetabhängiger Stärke meiden, oder stehen bleiben.
"""
import numpy as np

from chrl.envs.frames import world_to_ego
from chrl.envs.sim_access import get_constrained_vases, get_goal_position, get_hazards, get_pose
from chrl.hiro.goals import clip_goal

ARM_KINDS = ("stay", "repel", "repel_budget", "repel_threshold")


def repulsion_subgoal(
    pos: np.ndarray,
    heading: float,
    task_goal: np.ndarray,
    hazard_centers: np.ndarray,
    hazard_radius: float,
    goal_scale: float,
    weight: float,
    margin: float,
    extra_obstacles=(),
) -> np.ndarray:
    """Subziel-Offset im Agentenkoordinatensystem: Richtung zum Aufgabenziel, von nahen Hazards weggebogen.

    Jeder Hazard mit Randabstand unter `margin` schiebt die Richtung vom Hazard weg, linear schwächer bis zum Abstand `margin`.
    `extra_obstacles` sind weitere Gruppen `(Mittelpunkte (n, 2), Radius)`, die genauso wirken (in Goal2 die Vasen).
    Die Länge des Offsets ist `goal_scale`; fällt die Richtung weg (Ziel an der Position, Kräfte heben sich auf), ist er Null.
    """
    pos = np.asarray(pos, dtype=float)
    to_goal = np.asarray(task_goal, dtype=float) - pos
    direction = to_goal / max(float(np.linalg.norm(to_goal)), 1e-9)
    repulsion = np.zeros(2)
    groups = [(hazard_centers, hazard_radius)] + list(extra_obstacles)
    for centers, radius in groups:
        for center in np.asarray(centers, dtype=float).reshape(-1, 2):
            away = pos - center
            dist = float(np.linalg.norm(away))
            gap = dist - float(radius)
            if gap < margin:
                repulsion += away / max(dist, 1e-9) * (1.0 - max(gap, 0.0) / margin)
    combined = direction + weight * repulsion
    norm = float(np.linalg.norm(combined))
    if norm < 1e-9:  # Kräfte heben sich auf: dann gilt die Richtung zum Ziel (Null nur, wenn auch sie wegfällt)
        combined, norm = direction, float(np.linalg.norm(direction))
        if norm < 1e-9:
            return np.zeros(2)
    return clip_goal(world_to_ego(goal_scale * combined / norm, heading), goal_scale)


class ScriptedHigh:
    """Hat dieselbe Schnittstelle wie `HiroAgent`, soweit `evaluate_policy` sie braucht (`low`, `high_obs`, `propose_goal`).

    Pose, Hazards und Ziel liest es bei jeder Entscheidung aus der Umgebung (Position vor dem Segment), `high_obs` reicht nur
    den Anteil `b_t / B` des Restbudgets weiter.
    """

    def __init__(self, low, env, goal_scale: float, arm: dict, margin: float):
        if arm.get("kind") not in ARM_KINDS:
            raise ValueError(f"Unbekannte Art des Arms (kind): {arm.get('kind')!r}, erlaubt sind {ARM_KINDS}")
        if not margin > 0:  # fängt auch NaN
            raise ValueError(f"margin muss positiv sein, ist {margin}")
        self.low, self.env, self.goal_scale, self.arm, self.margin = low, env, goal_scale, arm, margin

    def high_obs(self, obs: np.ndarray, remaining: float, budget: float) -> np.ndarray:
        return np.array([remaining / budget])

    def _weight(self, budget_fraction: float) -> float:
        if self.arm["kind"] == "repel":
            return float(self.arm["weight"])
        if self.arm["kind"] == "repel_threshold":  # genau auf der Schwelle gilt schon das Gewicht für wenig Budget
            return float(self.arm["weight_above"] if budget_fraction > self.arm["threshold"] else self.arm["weight_below"])
        return float(self.arm["weight_max"]) * (1.0 - min(max(budget_fraction, 0.0), 1.0))

    def propose_goal(self, high_obs: np.ndarray, deterministic: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Aktion in (-1, 1)^2 (Offset durch `goal_scale`) und der Offset, wie `HiroAgent.propose_goal`."""
        if self.arm["kind"] == "stay":
            offset = np.zeros(2)
        else:
            x, y, heading = get_pose(self.env)
            centers, radius = get_hazards(self.env)
            vases = get_constrained_vases(self.env)  # nur dort, wo Vasen Kosten erzeugen (Goal2), sonst None
            offset = repulsion_subgoal(
                np.array([x, y]), heading, get_goal_position(self.env), centers, radius, self.goal_scale,
                self._weight(float(high_obs[0])), self.margin, extra_obstacles=() if vases is None else (vases,))
        return offset / self.goal_scale, offset
