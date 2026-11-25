"""Zugriff auf Position, Blickrichtung und Hazards im Safety-Gymnasium-Simulator.

Das ist Buchführung für die Schnittstelle zwischen den Ebenen und für die RQ3-Auswertung,
keine zusätzliche Information für die Policies.
"""
import numpy as np


def get_pose(env) -> tuple[float, float, float]:
    """Weltposition (x, y) und Blickrichtung (rad) des Agenten. Vorwärts zeigt die erste Spalte von `mat`."""
    agent = env.unwrapped.task.agent
    mat = np.asarray(agent.mat, dtype=float)
    heading = float(np.arctan2(mat[1, 0], mat[0, 0]))
    return float(agent.pos[0]), float(agent.pos[1]), heading


def get_goal_position(env) -> np.ndarray:
    """Weltposition (x, y) des aktuellen Ziels der Aufgabe. Das Ziel wird nach dem Erreichen neu gesetzt, also bei jeder Entscheidung neu lesen."""
    return np.asarray(env.unwrapped.task.goal.pos, dtype=float).reshape(-1)[:2]


def get_hazards(env) -> tuple[np.ndarray, float]:
    """Mittelpunkte der Hazards als Array der Form (n, 2) und ihr gemeinsamer Radius."""
    hazards = env.unwrapped.task.hazards
    centers = np.asarray(hazards.pos, dtype=float).reshape(-1, 3)[:, :2]
    return centers, float(hazards.size)


def _agent_radius(task) -> float:
    """Radius der Kugel des Agenten (Geom `agent`) aus dem MuJoCo-Modell; ohne Modell (Testattrappen) 0."""
    model = getattr(task, "model", None)
    if model is None:
        return 0.0
    return float(model.geom("agent").size[0])


def get_constrained_vases(env) -> tuple[np.ndarray, float] | None:
    """Mittelpunkte der Vasen (n, 2) und ihr Kontaktradius, aber nur, wenn Vasen Kosten erzeugen.

    In SafetyPointGoal2 kosten Vasen bei Berührung und wenn sie sich bewegen (`is_constrained`), in Goal1 kostet die eine Vase
    nichts: dann und ohne Vasen ist das Ergebnis `None`. Vasen sind bewegliche Würfel mit halber Kantenlänge `size`. Der Radius ist
    der Umkreis der Grundfläche (`size * sqrt(2)`) plus der Radius der Agentenkugel: so bedeutet Randabstand 0 wie bei den Hazards
    (Kosten, sobald der Mittelpunkt des Agenten im Kreis liegt) "ab hier kostet es". Die Positionen sind die aktuellen, also bei
    jeder Entscheidung neu lesen.
    """
    task = env.unwrapped.task
    vases = getattr(task, "vases", None)
    if vases is None or not getattr(vases, "is_constrained", False):
        return None
    positions = [np.asarray(p, dtype=float).reshape(-1)[:2] for p in vases.pos]
    if not positions:
        return None
    return np.array(positions).reshape(-1, 2), float(vases.size) * float(np.sqrt(2.0)) + _agent_radius(task)
