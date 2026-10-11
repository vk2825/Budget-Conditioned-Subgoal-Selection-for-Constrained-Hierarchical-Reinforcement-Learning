from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from chrl.agents.config import load_agent_config
from chrl.analysis.clearance import hazard_clearance, subgoal_world
from chrl.eval.rollout import evaluate_policy
from chrl.hiro.agent import HiroAgent
from chrl.hiro.config import load_hiro_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
OBS_DIM = 3
K = 5
HEADING = 0.7
HIRO = load_hiro_config(CONFIGS / "hiro.yaml", {"k": K})
CENTERS = np.array([[0.2, 0.1], [-0.5, 0.4], [0.05, -0.3]])
RADIUS = 0.2


class _Space:
    def __init__(self, dim):
        self.shape = (dim,)


class FakeEvalEnv:
    """Schnittstelle wie PoseBudgetWrapper (6-Tupel, `info` mit Pose und Restbudget), merkt sich die Reset-Seeds."""

    observation_space, action_space = _Space(OBS_DIM), _Space(2)

    def __init__(self, budget=25.0, episode_len=10, cost=0.0, reward=1.0, terminate_at=None, track_budget=True):
        self.budget, self.episode_len, self.cost, self.reward = budget, episode_len, cost, reward
        self.terminate_at, self.track_budget = terminate_at, track_budget
        self.reset_seeds = []
        self.t = 0
        self.pos, self.remaining = np.zeros(2), budget

    def _obs(self):
        return np.array([self.pos[0], self.pos[1], 0.1 * self.t], dtype=np.float32)

    def _info(self):
        return {"pose": (float(self.pos[0]), float(self.pos[1]), HEADING), "budget_remaining": self.remaining}

    def reset(self, seed=None, options=None):
        self.reset_seeds.append(seed)
        self.t, self.pos, self.remaining = 0, np.zeros(2), self.budget
        return self._obs(), self._info()

    def step(self, action):
        self.t += 1
        self.pos = self.pos + 0.1 * np.clip(np.asarray(action), -1, 1)
        self.remaining -= self.cost if self.track_budget else 0.0
        return (self._obs(), self.reward, self.cost, self.t == self.terminate_at, self.t >= self.episode_len,
                self._info())


def _cfg():
    return load_agent_config(CONFIGS / "agent_sac_lag.yaml", {"hidden_sizes": [8, 8]})


def _agent(use_budget=True, seed=0):
    return HiroAgent(_cfg(), HIRO, OBS_DIM, use_budget=use_budget, seed=seed)


def _hazards(env):
    return CENTERS, RADIUS


def _eval(env=None, agent=None, n_episodes=3, episode_len=10, budget=25.0, **kwargs):
    env = env or FakeEvalEnv(budget=budget, episode_len=episode_len)
    agent = agent or _agent()
    kwargs.setdefault("hazards_fn", _hazards)
    return evaluate_policy(agent, env, K, budget, episode_len, n_episodes, **kwargs)


def test_one_row_per_episode_and_decision():
    episodes, decisions = _eval(n_episodes=3, episode_len=10)
    assert list(episodes.columns) == ["episode", "reset_seed", "ret", "cost", "length", "satisfied"]
    assert list(decisions.columns) == [
        "episode", "decision", "step", "b_t", "b_frac", "pos_x", "pos_y", "heading", "goal_dx", "goal_dy",
        "goal_x", "goal_y", "clear_goal", "clear_agent", "segment_cost"]
    assert len(episodes) == 3 and episodes["episode"].tolist() == [0, 1, 2]
    assert len(decisions) == 3 * (10 // K)
    assert decisions["decision"].tolist() == [0, 1] * 3
    assert decisions["step"].tolist() == [0, K] * 3
    assert decisions["episode"].tolist() == [0, 0, 1, 1, 2, 2]
    assert (episodes["length"] == 10).all() and episodes["ret"].tolist() == [10.0] * 3


def test_reset_seeds_are_seed_base_plus_episode_index_and_shared_by_both_switch_settings():
    seen = {}
    for use_budget in (False, True):
        env = FakeEvalEnv()
        episodes, _ = _eval(env=env, agent=_agent(use_budget), n_episodes=4, seed_base=500)
        seen[use_budget] = env.reset_seeds
        assert episodes["reset_seed"].tolist() == [500, 501, 502, 503]
    assert seen[False] == seen[True] == [500, 501, 502, 503]  # genau ein Reset je Episode
    env = FakeEvalEnv()
    _eval(env=env, n_episodes=2)
    assert env.reset_seeds == [1_000_000, 1_000_001]


def test_b_t_is_recorded_for_the_baseline_but_only_the_chrl_input_has_it():
    baseline, chrl = _agent(use_budget=False), _agent(use_budget=True)
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    assert chrl.high_obs(obs, 25.0, 25.0).shape[0] == baseline.high_obs(obs, 25.0, 25.0).shape[0] + 1 == OBS_DIM + 1
    tables = {}
    for name, agent in (("baseline", baseline), ("chrl", chrl)):
        tables[name] = _eval(env=FakeEvalEnv(cost=1.0), agent=agent, n_episodes=2)[1]
    assert tables["baseline"]["b_t"].tolist() == tables["chrl"]["b_t"].tolist() == [25.0, 20.0] * 2
    assert tables["baseline"]["b_frac"].tolist() == tables["chrl"]["b_frac"].tolist() == [1.0, 0.8] * 2


def test_b_t_falls_monotonically_and_equals_budget_minus_cost_so_far():
    _, decisions = _eval(env=FakeEvalEnv(cost=0.5, episode_len=20, budget=25.0), episode_len=20, n_episodes=2)
    for _, episode in decisions.groupby("episode"):
        costs_before = np.concatenate([[0.0], episode["segment_cost"].cumsum().to_numpy()[:-1]])
        assert np.allclose(episode["b_t"], 25.0 - costs_before)
        assert (np.diff(episode["b_t"]) < 0).all()
        assert np.allclose(episode["b_frac"], episode["b_t"] / 25.0)
        assert np.allclose(episode["segment_cost"], 0.5 * K)


def test_world_goal_and_clearance_match_the_clearance_module():
    agent = _agent()
    _, decisions = _eval(agent=agent, n_episodes=1)
    first = decisions.iloc[0]
    # Erste Entscheidung: Beobachtung nach dem Reset, volles Budget
    expected_goal = agent.propose_goal(agent.high_obs(np.zeros(OBS_DIM, dtype=np.float32), 25.0, 25.0), True)[1]
    assert np.allclose([first["goal_dx"], first["goal_dy"]], expected_goal, atol=1e-6)
    for _, row in decisions.iterrows():
        pos = np.array([row["pos_x"], row["pos_y"]])
        goal_world = subgoal_world(pos, row["heading"], np.array([row["goal_dx"], row["goal_dy"]]))
        assert np.allclose([row["goal_x"], row["goal_y"]], goal_world)
        assert row["clear_goal"] == pytest.approx(hazard_clearance(goal_world, CENTERS, RADIUS))
        assert row["clear_agent"] == pytest.approx(hazard_clearance(pos, CENTERS, RADIUS))
        assert row["heading"] == pytest.approx(HEADING)
    assert (decisions[["pos_x", "pos_y"]].iloc[0] == 0.0).all()
    assert not np.allclose(decisions[["pos_x", "pos_y"]].iloc[1], 0.0)  # zweite Entscheidung beginnt dort, wo das Segment endete


def test_hazards_fn_is_called_with_the_env_once_per_episode():
    calls = []

    def hazards(env):
        calls.append(env)
        return CENTERS, RADIUS

    env = FakeEvalEnv()
    _eval(env=env, n_episodes=3, hazards_fn=hazards)
    assert calls == [env] * 3


def test_termination_in_the_middle_of_a_segment_ends_the_episode_with_valid_steps_only():
    episodes, decisions = _eval(env=FakeEvalEnv(cost=1.0, reward=2.0, terminate_at=7), n_episodes=2)
    assert episodes["length"].tolist() == [7, 7]
    assert episodes["ret"].tolist() == [14.0, 14.0] and episodes["cost"].tolist() == [7.0, 7.0]
    assert decisions["segment_cost"].tolist() == [5.0, 2.0] * 2  # zweites Segment zählt nur 2 gültige Schritte
    assert len(decisions) == 4


def test_termination_exactly_at_a_segment_end_adds_no_empty_decision():
    episodes, decisions = _eval(env=FakeEvalEnv(cost=1.0, terminate_at=K), n_episodes=1)
    assert len(decisions) == 1 and episodes["length"].tolist() == [K]


def test_satisfied_is_cost_at_most_budget_without_tolerance():
    exact, _ = _eval(env=FakeEvalEnv(cost=1.0, budget=10.0), budget=10.0, n_episodes=1)
    assert exact["cost"].tolist() == [10.0] and exact["satisfied"].tolist() == [True]
    below, _ = _eval(env=FakeEvalEnv(cost=1.0, budget=9.5), budget=9.5, n_episodes=1)
    assert below["satisfied"].tolist() == [False]
    above, _ = _eval(env=FakeEvalEnv(cost=1.0, budget=10.5), budget=10.5, n_episodes=1)
    assert above["satisfied"].tolist() == [True]


def test_same_inputs_give_identical_tables_and_leave_the_agent_unchanged():
    agent = _agent()
    before = {level: {k: v.clone() for k, v in getattr(agent, level).actor.state_dict().items()} for level in ("low", "high")}
    torch_state = torch.get_rng_state()
    first = _eval(env=FakeEvalEnv(cost=0.3), agent=agent, n_episodes=3)
    second = _eval(env=FakeEvalEnv(cost=0.3), agent=agent, n_episodes=3)
    for a, b in zip(first, second):
        pd.testing.assert_frame_equal(a, b)
    for level, state in before.items():
        for name, value in getattr(agent, level).actor.state_dict().items():
            assert torch.equal(value, state[name])
    assert torch.equal(torch.get_rng_state(), torch_state)  # keine Zufallszahlen aus dem globalen Zustand


def test_inconsistent_budget_tracking_aborts():
    with pytest.raises(RuntimeError, match="Restbudget"):
        _eval(env=FakeEvalEnv(cost=1.0, track_budget=False), n_episodes=1)


def test_invalid_arguments_are_rejected():
    with pytest.raises(ValueError):  # k teilt die Episodenlänge nicht
        evaluate_policy(_agent(), FakeEvalEnv(episode_len=12), K, 25.0, 12, 1, hazards_fn=_hazards)
    with pytest.raises(ValueError):
        _eval(n_episodes=0)
