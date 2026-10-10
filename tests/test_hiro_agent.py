from pathlib import Path

import numpy as np
import pytest
import torch

from chrl.agents.config import load_agent_config
from chrl.hiro.agent import HiroAgent
from chrl.hiro.config import load_hiro_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CFG = load_agent_config(CONFIGS / "agent_sac_lag.yaml", {"hidden_sizes": [8, 8]})
HIRO = load_hiro_config(CONFIGS / "hiro.yaml")
OBS_DIM = 60


def _agent(use_budget=True, seed=3):
    return HiroAgent(CFG, HIRO, OBS_DIM, use_budget=use_budget, seed=seed)


def _params(module):
    return {name: tensor.clone() for name, tensor in module.state_dict().items()}


def test_registered_hierarchy_defaults():
    assert (HIRO.k, HIRO.goal_scale, HIRO.relabel_candidates, HIRO.relabel_std) == (10, 2.0, 6, 0.5)


@pytest.mark.parametrize("k", [10, 25, 50])
def test_k_probe_configs_follow_the_measured_speed_and_fit_the_episodes(k):
    probe = load_hiro_config(CONFIGS / f"hiro_k{k}.yaml")
    assert probe.k == k
    assert probe.goal_scale == pytest.approx(0.03 * k)  # gemessene Dauergeschwindigkeit des Point: 0,03 m je Schritt
    assert probe.relabel_std == pytest.approx(0.25 * probe.goal_scale)
    assert all(episode_len % k == 0 for episode_len in (500, 1000, 2000)) and CFG.steps_per_epoch % k == 0


@pytest.mark.parametrize("override", [{"k": 0}, {"goal_scale": 0}, {"relabel_candidates": -1},
                                      {"relabel_std": 0}, {"k": 2.5}, {"unknown": 1}])
def test_bad_hierarchy_config_is_rejected(override):
    with pytest.raises(ValueError):
        load_hiro_config(CONFIGS / "hiro.yaml", override)


def test_high_obs_width_depends_only_on_the_flag():
    obs = np.zeros(OBS_DIM)
    assert _agent(True).high_obs(obs, 25.0, 25.0).shape == (OBS_DIM + 1,)
    assert _agent(False).high_obs(obs, 25.0, 25.0).shape == (OBS_DIM,)


def test_budget_is_scaled_by_B_and_stays_finite_when_overspent():
    agent, obs = _agent(True), np.zeros(OBS_DIM)
    assert agent.high_obs(obs, 25.0, 25.0)[-1] == pytest.approx(1.0)
    assert agent.high_obs(obs, 15.0, 25.0)[-1] == pytest.approx(0.6)
    assert agent.high_obs(obs, -10.0, 25.0)[-1] == pytest.approx(-0.4)
    assert np.array_equal(agent.high_obs(obs, 5.0, 10.0)[:-1], obs)  # Beobachtung bleibt unverändert


def test_invalid_budget_inputs_are_errors():
    agent, obs = _agent(True), np.zeros(OBS_DIM)
    with pytest.raises(ValueError):
        agent.high_obs(obs, 5.0, 0.0)
    with pytest.raises(FloatingPointError):
        agent.high_obs(obs, float("nan"), 25.0)


def test_network_input_widths():
    chrl, baseline = _agent(True), _agent(False)
    assert chrl.low.actor.net[0].in_features == OBS_DIM + 2 == baseline.low.actor.net[0].in_features
    assert chrl.high.actor.net[0].in_features == OBS_DIM + 1
    assert baseline.high.actor.net[0].in_features == OBS_DIM


def test_low_level_is_cost_blind_and_high_level_has_a_cost_critic():
    agent = _agent()
    assert agent.low.cost_critic is None and agent.high.cost_critic is not None


def test_lambda_lr_high_scales_with_k():
    assert _agent().lambda_lr_high == pytest.approx(CFG.lambda_lr * HIRO.k)


def test_baseline_and_chrl_start_identical_except_for_the_first_high_level_layer():
    baseline, chrl = _agent(False, seed=3), _agent(True, seed=3)
    for module_a, module_b in ((baseline.low.actor, chrl.low.actor),
                               (baseline.low.reward_critics, chrl.low.reward_critics)):
        a, b = _params(module_a), _params(module_b)
        assert all(torch.equal(a[key], b[key]) for key in a)  # Low-Level komplett gleich
    high_pairs = [(baseline.high.actor, chrl.high.actor), (baseline.high.reward_critics[0], chrl.high.reward_critics[0]),
                  (baseline.high.reward_critics[1], chrl.high.reward_critics[1]),
                  (baseline.high.cost_critic, chrl.high.cost_critic)]
    for a, b in high_pairs:
        assert a.net[0].weight.shape != b.net[0].weight.shape
        for index in (2, 4):
            assert torch.equal(a.net[index].weight, b.net[index].weight)


def test_levels_and_seeds_start_differently():
    agent, other = _agent(seed=3), _agent(seed=4)
    assert not torch.equal(agent.low.actor.net[2].weight, agent.high.actor.net[2].weight)  # Low-Level != High-Level
    assert not torch.equal(agent.low.actor.net[2].weight, other.low.actor.net[2].weight)


def test_propose_goal_is_the_action_scaled_per_axis():
    agent = _agent()
    obs = agent.high_obs(np.random.default_rng(0).normal(size=OBS_DIM), 25.0, 25.0)
    for _ in range(20):
        action, goal = agent.propose_goal(obs)
        assert action.shape == goal.shape == (2,) and np.abs(action).max() <= 1.0
        assert np.allclose(goal, HIRO.goal_scale * action) and np.abs(goal).max() <= HIRO.goal_scale


def test_state_dict_roundtrip_restores_both_levels():
    agent, other = _agent(seed=3), _agent(seed=9)
    other.load_state_dict(agent.state_dict())
    low_obs, high_obs = np.ones(OBS_DIM + 2, dtype=np.float32), np.ones(OBS_DIM + 1, dtype=np.float32)
    assert np.array_equal(agent.low.act(low_obs, deterministic=True), other.low.act(low_obs, deterministic=True))
    assert np.array_equal(agent.high.act(high_obs, deterministic=True), other.high.act(high_obs, deterministic=True))
