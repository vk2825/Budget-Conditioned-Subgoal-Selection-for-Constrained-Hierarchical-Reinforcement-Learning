import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch

from chrl.agents.config import load_agent_config
from chrl.config import config_hash
from chrl.hiro.agent import HiroAgent
from chrl.hiro.config import HiroConfig, load_hiro_config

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


def _floored(floor):
    return HiroAgent(CFG, dataclasses.replace(HIRO, budget_floor=floor), OBS_DIM, use_budget=True, seed=3)


def test_the_budget_floor_is_off_by_default_and_old_configs_without_the_key_still_load():
    assert HIRO.budget_floor is None
    assert all(load_hiro_config(CONFIGS / name).budget_floor is None for name in ("hiro_k10.yaml", "hiro_k25.yaml"))
    old = {"k": 10, "goal_scale": 2.0, "relabel_candidates": 6, "relabel_std": 0.5}  # hiro_config.json eines älteren Laufs
    assert HiroConfig(**old).budget_floor is None


def test_the_budget_floor_limits_only_the_network_input_from_below():
    obs = np.zeros(OBS_DIM)
    agent = _floored(-1.0)
    assert agent.high_obs(obs, -10.0, 25.0)[-1] == pytest.approx(-0.4)  # über der Grenze: unverändert
    assert agent.high_obs(obs, -25.0, 25.0)[-1] == pytest.approx(-1.0)  # genau auf der Grenze
    assert agent.high_obs(obs, -600.0, 10.0)[-1] == pytest.approx(-1.0)  # weit darunter: abgeschnitten
    assert agent.high_obs(obs, 15.0, 25.0)[-1] == pytest.approx(0.6)
    assert np.array_equal(agent.high_obs(obs, -600.0, 10.0)[:-1], obs)
    assert _floored(None).high_obs(obs, -600.0, 10.0)[-1] == pytest.approx(-60.0)  # ohne Grenze wie bisher
    baseline = HiroAgent(CFG, dataclasses.replace(HIRO, budget_floor=-1.0), OBS_DIM, use_budget=False, seed=3)
    assert baseline.high_obs(obs, -600.0, 10.0).shape == (OBS_DIM,)  # die Baseline sieht b_t nie


@pytest.mark.parametrize("floor", [-1.0, 0.0, -0.5])
def test_valid_budget_floors_load_from_an_override(floor):
    assert load_hiro_config(CONFIGS / "hiro.yaml", {"budget_floor": floor}).budget_floor == floor


@pytest.mark.parametrize("floor", [0.5, 1.0, float("nan"), float("-inf"), "abc"])
def test_invalid_budget_floors_are_rejected(floor):
    with pytest.raises(ValueError, match="budget_floor"):
        load_hiro_config(CONFIGS / "hiro.yaml", {"budget_floor": floor})


def test_the_budget_floor_changes_the_hierarchy_fingerprint():
    plain = config_hash(dataclasses.asdict(HIRO))
    assert config_hash(dataclasses.asdict(dataclasses.replace(HIRO, budget_floor=-1.0))) != plain
    assert config_hash(dataclasses.asdict(dataclasses.replace(HIRO, budget_floor=-2.0))) != plain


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


def test_default_hash_unchanged():
    # Fingerabdruck eines fertigen Laufs des Hauptsweeps (summary.json, hiro_config_hash): bleibt bei Standardwerten gleich.
    cfg = load_hiro_config(CONFIGS / "hiro_k25.yaml", {"budget_floor": -1})
    assert config_hash(cfg.to_dict()) == "726134dcb7bc"
    assert config_hash(dataclasses.asdict(cfg)) != "726134dcb7bc"  # asdict enthielte die neuen Felder
    assert "cost_signal" not in cfg.to_dict() and "overshoot_limit_frac" not in cfg.to_dict()
    over = load_hiro_config(CONFIGS / "hiro_k25.yaml", {"budget_floor": -1, "cost_signal": "overshoot", "overshoot_limit_frac": 0.2})
    assert config_hash(over.to_dict()) != "726134dcb7bc"
    assert over.to_dict()["cost_signal"] == "overshoot" and over.to_dict()["overshoot_limit_frac"] == 0.2


def test_old_configs_without_the_cost_signal_keys_still_load():
    assert HIRO.cost_signal == "expected" and HIRO.overshoot_limit_frac is None
    old = {"k": 10, "goal_scale": 2.0, "relabel_candidates": 6, "relabel_std": 0.5, "budget_floor": -1.0}
    assert HiroConfig(**old).cost_signal == "expected"
    assert HiroConfig(**HIRO.to_dict()) == HIRO  # hiro_config.json (ohne Standardschluessel) laesst sich wieder einlesen


@pytest.mark.parametrize("overrides", [
    {"cost_signal": "foo"},
    {"cost_signal": "overshoot"},
    {"cost_signal": "overshoot", "overshoot_limit_frac": 0},
    {"cost_signal": "overshoot", "overshoot_limit_frac": -0.1},
    {"cost_signal": "overshoot", "overshoot_limit_frac": float("nan")},
    {"cost_signal": "overshoot", "overshoot_limit_frac": float("inf")},
    {"cost_signal": "overshoot", "overshoot_limit_frac": "abc"},
])
def test_cost_signal_validation(overrides):
    with pytest.raises(ValueError):
        load_hiro_config(CONFIGS / "hiro.yaml", overrides)


def test_overshoot_limit_frac_without_overshoot_mode_is_rejected():
    # Ein vergessenes cost_signal=overshoot wuerde sonst still im Modus expected trainieren.
    with pytest.raises(ValueError, match="overshoot_limit_frac"):
        load_hiro_config(CONFIGS / "hiro.yaml", {"overshoot_limit_frac": 0.2})
    with pytest.raises(ValueError, match="overshoot_limit_frac"):
        dataclasses.replace(HIRO, overshoot_limit_frac=0.2)


def test_cost_signal_validation_also_covers_direct_construction():
    with pytest.raises(ValueError):
        dataclasses.replace(HIRO, cost_signal="overshoot")
    assert dataclasses.replace(HIRO, cost_signal="overshoot", overshoot_limit_frac=0.2).overshoot_limit_frac == 0.2
