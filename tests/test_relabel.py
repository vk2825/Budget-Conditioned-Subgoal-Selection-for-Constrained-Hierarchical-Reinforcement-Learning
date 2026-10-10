import copy

import numpy as np
import pytest
import torch

from chrl.agents.networks import GaussianActor
from chrl.envs.frames import update_goal
from chrl.hiro.relabel import candidate_goals, propagate_goals, relabel
from chrl.hiro.segment import Segment

RADIUS = 2.0
K = 10


class StubActor:
    """Gewünschte Aktion ist das Rest-Subziel geteilt durch den Radius; log_prob ist das negative Fehlerquadrat."""

    def log_prob(self, obs, action):
        return -((action - obs[:, -2:] / RADIUS) ** 2).sum(dim=-1)


class NanActor:
    def log_prob(self, obs, action):
        return torch.full((obs.shape[0],), float("nan"))


def _segment(goal=(-1.5, 1.0), step=0.1, k=K, valid_len=None, obs_dim=60, acts=None):
    poses = np.zeros((k + 1, 3))
    poses[:, 0] = step * np.arange(k + 1)
    return Segment(
        obs=np.zeros((k + 1, obs_dim)), acts=np.zeros((k, 2)) if acts is None else acts, poses=poses,
        goals=np.tile(np.asarray(goal, dtype=float), (k + 1, 1)), rewards=np.zeros(k), costs=np.zeros(k),
        budget_before=25.0, budget_after=-3.0, valid_len=k if valid_len is None else valid_len, terminated=False,
    )


def _acts_for(goal_world_x, k=K, step=0.1):
    """Aktionen, die genau zu einem Weltziel auf der x-Achse passen: Rest-Subziel (x - step*i) geteilt durch den Radius."""
    return np.array([[(goal_world_x - step * i) / RADIUS, 0.0] for i in range(k)])


def _relabel(segments, actor=None, seed=0, **kwargs):
    return relabel(actor or StubActor(), segments, RADIUS, rng=np.random.default_rng(seed), **kwargs)


def test_picks_goal_that_explains_actions():
    # Der Agent ist 1.0 nach vorn gefahren und hat dabei Aktionen gewählt, die zum erreichten Ziel (1, 0) passen,
    # nicht zum ursprünglichen Ziel (-1.5, 1.0).
    segment = _segment(acts=_acts_for(1.0))
    assert _relabel([segment])[0] == pytest.approx([1.0, 0.0], abs=1e-6)


def test_original_goal_is_kept_when_it_explains_the_actions_best():
    # Aktionen passen zum ursprünglichen Ziel (1.5, 0.5) am besten, erreicht wurde (1, 0).
    original = np.array([1.5, 0.5])
    acts = np.array([[(original[0] - 0.1 * i) / RADIUS, original[1] / RADIUS] for i in range(K)])
    assert _relabel([_segment(goal=original, acts=acts)])[0] == pytest.approx(original, abs=1e-6)


def test_original_and_achieved_always_candidates():
    rng = np.random.default_rng(0)
    candidates = candidate_goals(np.array([0.7, 0.2]), np.array([-1.0, 1.0]), RADIUS, 6, 0.5, rng)
    assert candidates.shape == (8, 2)
    assert candidates[0] == pytest.approx([-1.0, 1.0]) and candidates[1] == pytest.approx([0.7, 0.2])


def test_candidates_work_batched():
    rng = np.random.default_rng(0)
    candidates = candidate_goals(np.zeros((5, 2)), np.ones((5, 2)), RADIUS, 6, 0.5, rng)
    assert candidates.shape == (5, 8, 2)


def test_result_and_all_candidates_stay_within_the_radius():
    rng = np.random.default_rng(0)
    candidates = candidate_goals(np.array([5.0, 5.0]), np.array([-4.0, 0.0]), RADIUS, 6, 0.5, rng)
    assert np.linalg.norm(candidates, axis=-1).max() <= RADIUS + 1e-9
    far = _segment(step=1.0, acts=_acts_for(10.0, step=1.0))  # erreichtes Ziel liegt bei 10, weit außerhalb
    assert np.linalg.norm(_relabel([far])[0]) <= RADIUS + 1e-9


def test_finite_with_actions_at_the_boundary_and_a_real_actor():
    torch.manual_seed(0)
    actor = GaussianActor(obs_dim=62, act_dim=2, hidden=(8, 8))
    acts = np.where(np.arange(2 * K).reshape(K, 2) % 2 == 0, 1.0, -1.0)  # exakt auf +-1
    result = _relabel([_segment(acts=acts)], actor=actor)
    assert np.isfinite(result).all() and result.shape == (1, 2)


def test_segments_and_budget_fields_stay_untouched():
    segments = [_segment(acts=_acts_for(1.0)), _segment(goal=(0.5, 0.5), acts=_acts_for(0.5))]
    before = copy.deepcopy(segments)
    _relabel(segments)
    for a, b in zip(segments, before):
        for name in ("obs", "acts", "poses", "goals", "rewards", "costs"):
            assert np.array_equal(getattr(a, name), getattr(b, name))
        assert (a.budget_before, a.budget_after, a.valid_len) == (b.budget_before, b.budget_after, b.valid_len)


def test_invalid_steps_are_ignored_even_when_they_hold_garbage():
    k, valid = 5, 3
    acts = np.zeros((k, 2))
    acts[:valid] = _acts_for(0.3, k=valid)  # passt zum erreichten Ziel (0.3, 0)
    clean = _segment(k=k, valid_len=valid, acts=acts.copy())
    garbage = _segment(k=k, valid_len=valid, acts=acts.copy())
    garbage.acts[valid:] = np.nan
    garbage.obs[valid + 1:] = np.nan
    garbage.poses[valid + 1:] = np.nan
    expected = _relabel([clean])
    assert _relabel([garbage]) == pytest.approx(expected, abs=1e-9)
    assert expected[0] == pytest.approx([0.3, 0.0], abs=1e-6)


def test_propagated_goals_match_the_chain_of_update_goal():
    rng = np.random.default_rng(1)
    poses = np.column_stack([np.cumsum(rng.normal(0, 0.1, (K + 1, 2)), axis=0), np.cumsum(rng.normal(0, 0.3, K + 1))])
    candidate = np.array([[0.8, -0.4]])
    closed_form = propagate_goals(candidate[None], poses[None], K)[0, 0]  # (K, 2)
    goal = candidate[0]
    for i in range(K):
        assert closed_form[i] == pytest.approx(goal, abs=1e-9)
        goal = update_goal(goal, poses[i, :2], poses[i, 2], poses[i + 1, :2], poses[i + 1, 2])


def test_same_rng_gives_the_same_result_and_nonfinite_scores_abort():
    torch.manual_seed(0)
    actor = GaussianActor(obs_dim=62, act_dim=2, hidden=(8, 8))
    segment = _segment(acts=np.full((K, 2), 0.3))
    assert np.array_equal(_relabel([segment], actor=actor, seed=3), _relabel([segment], actor=actor, seed=3))
    with pytest.raises(FloatingPointError):
        _relabel([segment], actor=NanActor())
