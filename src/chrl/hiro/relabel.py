"""Off-Policy-Correction wie in HIRO: gespeicherte Subziele werden neu zugeordnet.

Das High-Level hat ein Subziel gewählt, als das Low-Level noch anders war. Beim Lernen aus dem Puffer wird unter einigen
Kandidaten das Ziel gewählt, unter dem das aktuelle Low-Level die damals gespeicherten Aktionen am wahrscheinlichsten
gewählt hätte. Das Restbudget `b_t` gehört zum damals beobachteten Zustand und wird nicht angefasst.
"""
import numpy as np
import torch

from chrl.guards import require_finite
from chrl.hiro.goals import clip_goal
from chrl.hiro.segment import Segment


def _rotate(vectors: np.ndarray, heading: np.ndarray, inverse: bool) -> np.ndarray:
    """Vektoren (letzte Achse 2) mit der Blickrichtung drehen; `heading` passt per Broadcasting zu den Vektoren."""
    c, s = np.cos(heading), np.sin(heading)
    if inverse:  # Weltrichtung -> Agenten-Koordinatensystem
        return np.stack([c * vectors[..., 0] + s * vectors[..., 1], -s * vectors[..., 0] + c * vectors[..., 1]], axis=-1)
    return np.stack([c * vectors[..., 0] - s * vectors[..., 1], s * vectors[..., 0] + c * vectors[..., 1]], axis=-1)


def candidate_goals(
    achieved_ego: np.ndarray, goal_ego: np.ndarray, scale: float, n_random: int, std: float, rng: np.random.Generator
) -> np.ndarray:
    """Kandidaten (..., n_random + 2, 2): ursprüngliches Ziel, erreichtes Ziel und `n_random` Gauß-Stichproben um das
    erreichte Ziel, alle auf das Quadrat [-scale, scale]^2 begrenzt. Führende Achsen (z. B. die Batch-Achse) bleiben erhalten."""
    achieved = np.asarray(achieved_ego, dtype=float)
    goal = np.asarray(goal_ego, dtype=float)
    noise = rng.normal(0.0, std, size=(*achieved.shape[:-1], n_random, 2))
    candidates = np.concatenate([goal[..., None, :], achieved[..., None, :], achieved[..., None, :] + noise], axis=-2)
    return clip_goal(candidates, scale)


def propagate_goals(candidates: np.ndarray, poses: np.ndarray, k: int) -> np.ndarray:
    """Rest-Subziel der Kandidaten (B, C, 2) im Agenten-Koordinatensystem jedes der ersten `k` Schritte: (B, C, k, 2).

    Das Weltziel bleibt fest; gleichwertig zur Kette von `update_goal`, aber ohne Schleife über Schritte.
    """
    pos, heading = poses[:, :, :2], poses[:, :, 2]
    goal_world = pos[:, None, 0, :] + _rotate(candidates, heading[:, None, 0], inverse=False)  # (B, C, 2)
    offset = goal_world[:, :, None, :] - pos[:, None, :k, :]  # (B, C, k, 2)
    return _rotate(offset, heading[:, None, :k], inverse=True)


def relabel_arrays(
    low_actor, obs: np.ndarray, acts: np.ndarray, poses: np.ndarray, goal0: np.ndarray, valid_len: np.ndarray,
    scale: float, rng: np.random.Generator, n_random: int = 6, std: float = 0.5,
) -> np.ndarray:
    """Wie `relabel`, auf gestapelten Arrays: obs (B, k+1, D), acts (B, k, A), poses (B, k+1, 3), goal0 (B, 2)."""
    batch, k = acts.shape[:2]
    valid_len = np.asarray(valid_len)
    if (valid_len < 1).any() or (valid_len > k).any():
        raise ValueError(f"valid_len muss zwischen 1 und {k} liegen: {valid_len}")
    index = np.arange(batch)
    valid = np.arange(k)[None, :] < valid_len[:, None]  # (B, k)

    achieved = _rotate(poses[index, valid_len, :2] - poses[:, 0, :2], poses[:, 0, 2], inverse=True)
    candidates = candidate_goals(achieved, goal0, scale, n_random, std, rng)  # (B, C, 2)
    ego = propagate_goals(candidates, poses, k)  # (B, C, k, 2)
    n_candidates = candidates.shape[1]

    low_in = np.concatenate([np.broadcast_to(obs[:, None, :k, :], (batch, n_candidates, k, obs.shape[-1])), ego], axis=-1)
    act_in = np.broadcast_to(acts[:, None], (batch, n_candidates, k, acts.shape[-1]))
    mask = valid[:, None, :, None]
    low_in, act_in = np.where(mask, low_in, 0.0), np.where(mask, act_in, 0.0)  # Reste hinter dem Ende zählen nicht

    with torch.no_grad():
        logp = low_actor.log_prob(
            torch.as_tensor(low_in.reshape(-1, low_in.shape[-1]), dtype=torch.float32),
            torch.as_tensor(act_in.reshape(-1, act_in.shape[-1]), dtype=torch.float32),
        ).numpy().reshape(batch, n_candidates, k)
    require_finite("Relabeling", log_wahrscheinlichkeit=logp)
    scores = np.where(valid[:, None, :], logp, 0.0).sum(axis=-1)  # (B, C)
    return candidates[index, scores.argmax(axis=1)]


def relabel(
    low_actor, batch_segments: list[Segment], scale: float, *, rng: np.random.Generator, n_random: int = 6, std: float = 0.5,
) -> np.ndarray:
    """Neues Subziel je Segment, Form (len, 2). Die Segmente selbst bleiben unverändert."""
    return relabel_arrays(
        low_actor,
        np.stack([s.obs for s in batch_segments]), np.stack([s.acts for s in batch_segments]),
        np.stack([s.poses for s in batch_segments]), np.stack([s.goals[0] for s in batch_segments]),
        np.array([s.valid_len for s in batch_segments]), scale, rng, n_random, std,
    )
