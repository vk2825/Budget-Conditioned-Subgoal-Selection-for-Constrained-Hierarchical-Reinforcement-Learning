import numpy as np
import pytest

from chrl.envs.frames import ego_to_world
from chrl.hiro.segment import run_segment, validate_horizon


class _Space:
    shape = (2,)


class FakeEnv:
    """6-Tupel-Schnittstelle wie PoseBudgetWrapper. Position wandert um 0.1·Aktion, Blickrichtung dreht um `turn` je Schritt."""

    action_space = _Space()

    def __init__(self, budget=25.0, turn=0.0, cost_per_step=0.0, terminate_at=None, truncate_at=None):
        self.turn, self.cost, self.terminate_at, self.truncate_at = turn, cost_per_step, terminate_at, truncate_at
        self.t, self.pos, self.heading, self.remaining = 0, np.zeros(2), 0.0, budget

    def step(self, action):
        self.t += 1
        self.pos = self.pos + 0.1 * np.asarray(action)
        self.heading += self.turn
        self.remaining -= self.cost
        info = {"pose": (float(self.pos[0]), float(self.pos[1]), self.heading), "budget_remaining": self.remaining}
        return self.pos.copy(), 1.0, self.cost, self.t == self.terminate_at, self.t == self.truncate_at, info


class StubLow:
    def act(self, obs, deterministic=False):
        return np.array([1.0, 0.0])


START = dict(obs=np.zeros(2), pose=(0.0, 0.0, 0.0), goal_ego=np.array([1.0, 0.0]))


def _run(env, k=5, **kwargs):
    return run_segment(env, StubLow(), **START, k=k, rng=np.random.default_rng(0), **kwargs)


def test_segment_sums_over_k():
    seg = _run(FakeEnv(cost_per_step=0.5), k=4)
    assert (seg.valid_len, seg.terminated) == (4, False)
    assert seg.reward_sum == pytest.approx(4.0) and seg.cost_sum == pytest.approx(2.0)


def test_goal_propagation_keeps_world_goal_fixed():
    seg = _run(FakeEnv(turn=0.1), k=5)
    for i in range(6):
        world = np.array(seg.poses[i][:2]) + ego_to_world(seg.goals[i], seg.poses[i][2])
        assert np.allclose(world, [1.0, 0.0])


def test_budget_before_after_follow_costs():
    seg = _run(FakeEnv(budget=25.0, cost_per_step=2.0), k=5)
    assert seg.budget_before == pytest.approx(25.0) and seg.budget_after == pytest.approx(15.0)


def test_early_termination_sets_valid_len_and_mask():
    seg = _run(FakeEnv(terminate_at=3), k=5)
    assert (seg.valid_len, seg.terminated) == (3, True)
    assert not seg.rewards[3:].any() and not seg.acts[3:].any()
    assert seg.reward_sum == pytest.approx(3.0)


def test_truncation_in_the_middle_of_a_segment_is_an_error_but_at_the_end_is_fine():
    with pytest.raises(RuntimeError):
        _run(FakeEnv(truncate_at=3), k=5)
    assert _run(FakeEnv(truncate_at=5), k=5).valid_len == 5


def test_k_not_dividing_T_raises():
    validate_horizon(1000, 10)
    with pytest.raises(ValueError):
        validate_horizon(1000, 7)
    with pytest.raises(ValueError):
        validate_horizon(1000, 0)


def test_low_transitions_contain_no_cost_field():
    seen = []
    _run(FakeEnv(cost_per_step=1.0), k=3, on_low_transition=seen.append)
    assert len(seen) == 3
    assert set(seen[0]) == {"obs", "act", "reward", "done", "next_obs"}
    assert seen[0]["reward"] == pytest.approx(-0.9)  # Rest-Offset nach dem ersten Schritt (0.9, 0)
    assert seen[0]["obs"].shape == (4,) and not any(t["done"] for t in seen)


def test_random_actions_do_not_call_the_low_level_and_follow_rng():
    a = run_segment(FakeEnv(), None, **START, k=4, rng=np.random.default_rng(7), random_actions=True)
    b = run_segment(FakeEnv(), None, **START, k=4, rng=np.random.default_rng(7), random_actions=True)
    assert np.array_equal(a.acts, b.acts) and np.abs(a.acts).max() <= 1.0


def test_terminated_together_with_truncated_still_bootstraps_like_omnisafe():
    seen = []
    seg = _run(FakeEnv(terminate_at=5, truncate_at=5), k=5, on_low_transition=seen.append)
    assert seg.terminated is False and seen[-1]["done"] is False


def test_k_must_be_positive():
    with pytest.raises(ValueError):
        _run(FakeEnv(), k=0)


def test_nonfinite_action_or_cost_aborts_instead_of_being_recorded():
    class NanLow:
        def act(self, obs, deterministic=False):
            return np.array([np.nan, 0.0])

    with pytest.raises(FloatingPointError):
        run_segment(FakeEnv(), NanLow(), **START, k=3, rng=np.random.default_rng(0))
    with pytest.raises(FloatingPointError):
        _run(FakeEnv(cost_per_step=float("nan")), k=3)


class _CostsEnv(FakeEnv):
    """Kosten je Schritt aus einer Liste (ein Eintrag pro Umgebungsschritt)."""

    def __init__(self, costs, budget):
        super().__init__(budget=budget)
        self.costs = list(costs)

    def step(self, action):
        self.cost = self.costs[self.t]
        return super().step(action)


def _segments(costs, budget, k):
    env, segs = _CostsEnv(costs, budget), []
    obs, pose = np.zeros(2), (0.0, 0.0, 0.0)
    for _ in range(len(costs) // k):
        seg = run_segment(env, StubLow(), obs, pose, np.array([1.0, 0.0]), k, np.random.default_rng(0))
        segs.append(seg)
        obs, pose = seg.obs[seg.valid_len], tuple(float(x) for x in seg.poses[seg.valid_len])
    return segs


def test_overshoot_telescopes():
    # B = 4, Segmentkosten 1, 2, 2, 1: Summe 6, Ueberschreitung max(0, 6 - 4) = 2, aufgeteilt auf die Segmente.
    segs = _segments([1, 2, 2, 1], budget=4.0, k=1)
    assert [round(seg.overshoot, 6) for seg in segs] == [0.0, 0.0, 1.0, 1.0]
    assert sum(seg.overshoot for seg in segs) == pytest.approx(2.0)
    assert segs[0].overshoot == 0.0  # bleibt im positiven Budget


def test_a_segment_at_negative_budget_counts_its_full_cost_as_overshoot():
    segs = _segments([5, 2], budget=4.0, k=1)  # nach Schritt 1 Budget -1, Schritt 2 kostet 2 bei bereits negativem Budget
    assert segs[0].overshoot == pytest.approx(1.0)
    assert segs[1].overshoot == pytest.approx(2.0)


def test_overshoot_telescopes_to_twice_the_budget_for_triple_cost():
    # Zweiter Teleskopfall: Gesamtkosten 3 * B ergeben die Summe 2 * B. Die Pruefung mit budget_floor liegt in test_train_hiro.py.
    segs = _segments([3, 3, 3, 3], budget=4.0, k=1)
    assert sum(seg.overshoot for seg in segs) == pytest.approx(8.0)
