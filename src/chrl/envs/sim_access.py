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
