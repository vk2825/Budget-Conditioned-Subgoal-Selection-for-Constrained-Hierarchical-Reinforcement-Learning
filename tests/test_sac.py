from pathlib import Path

import numpy as np
import pytest
import torch

from chrl.agents.config import load_agent_config
from chrl.agents.sac import SACAgent

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
OBS_DIM, ACT_DIM = 5, 2


def _cfg(**overrides):
    return load_agent_config(CONFIGS / "agent_sac_lag.yaml", {"hidden_sizes": [16, 16], **overrides})


def _batch(n=32, seed=0, reward=0.0, cost=0.0, done=0.0):
    g = torch.Generator().manual_seed(seed)
    return {
        "obs": torch.randn(n, OBS_DIM, generator=g),
        "act": torch.rand(n, ACT_DIM, generator=g) * 2 - 1,
        "reward": torch.full((n,), reward),
        "cost": torch.full((n,), cost),
        "done": torch.full((n,), done),
        "next_obs": torch.randn(n, OBS_DIM, generator=g),
    }


def _flat(params):
    return torch.cat([p.detach().flatten().clone() for p in params])


def _actor(agent):
    return _flat(agent.actor.parameters())


def test_reward_critic_fits_constant_target():
    agent = SACAgent(_cfg(), OBS_DIM, ACT_DIM, use_cost=False, seed=0)
    batch = _batch(reward=1.0, done=1.0)
    for _ in range(300):
        agent.update(batch, 0.0)
    q = agent.reward_critics[0](batch["obs"], batch["act"])
    assert abs(q.mean().item() - 1.0) < 0.1


def test_actor_updates_only_every_policy_delay():
    agent = SACAgent(_cfg(), OBS_DIM, ACT_DIM, use_cost=False, seed=0)
    batch = _batch()
    start = _actor(agent)
    agent.update(batch, 0.0)
    assert torch.equal(_actor(agent), start)  # 1. Aufruf: kein Actor-Schritt
    agent.update(batch, 0.0)
    after_two = _actor(agent)
    assert not torch.equal(after_two, start)  # 2. Aufruf: Actor-Schritt
    agent.update(batch, 0.0)
    assert torch.equal(_actor(agent), after_two)  # 3. Aufruf: wieder keiner
    agent.update(batch, 0.0)
    assert not torch.equal(_actor(agent), after_two)  # 4. Aufruf: Schritt


def test_polyak_moves_target_by_polyak_fraction_only_on_actor_steps():
    tau = 0.1
    agent = SACAgent(_cfg(polyak=tau), OBS_DIM, ACT_DIM, use_cost=False, seed=0)
    batch = _batch()
    initial_target = _flat(agent.target_reward_critics.parameters())
    agent.update(batch, 0.0)
    assert torch.equal(_flat(agent.target_reward_critics.parameters()), initial_target)
    target_before = _flat(agent.target_reward_critics.parameters())
    agent.update(batch, 0.0)
    online_after = _flat(agent.reward_critics.parameters())
    expected = (1 - tau) * target_before + tau * online_after
    assert torch.allclose(_flat(agent.target_reward_critics.parameters()), expected, atol=1e-6)


def test_lambda_weights_cost_gradient():
    cfg = _cfg(policy_delay=1, actor_lr=1e-2)
    batch = _batch(cost=3.0)
    with_cost_zero = SACAgent(cfg, OBS_DIM, ACT_DIM, use_cost=True, seed=0)
    without_cost = SACAgent(cfg, OBS_DIM, ACT_DIM, use_cost=False, seed=0)
    with_cost_lambda = SACAgent(cfg, OBS_DIM, ACT_DIM, use_cost=True, seed=0)
    with_cost_zero.update(batch, 0.0)
    without_cost.update(batch, 0.0)
    with_cost_lambda.update(batch, 5.0)
    assert torch.allclose(_actor(with_cost_zero), _actor(without_cost), atol=1e-7)
    assert not torch.allclose(_actor(with_cost_zero), _actor(with_cost_lambda), atol=1e-7)


def test_without_cost_has_no_cost_critic_and_lambda_is_ignored():
    cfg = _cfg(policy_delay=1)
    a = SACAgent(cfg, OBS_DIM, ACT_DIM, use_cost=False, seed=0)
    b = SACAgent(cfg, OBS_DIM, ACT_DIM, use_cost=False, seed=0)
    assert a.cost_critic is None
    batch = _batch(cost=3.0)
    a.update(batch, 0.0)
    b.update(batch, 3.0)
    assert torch.equal(_actor(a), _actor(b))


def test_cost_blind_agent_needs_no_cost_field_but_cost_agent_does():
    batch = _batch()
    del batch["cost"]
    SACAgent(_cfg(), OBS_DIM, ACT_DIM, use_cost=False, seed=0).update(batch, 0.0)
    with pytest.raises(KeyError):
        SACAgent(_cfg(), OBS_DIM, ACT_DIM, use_cost=True, seed=0).update(batch, 0.0)


def test_update_returns_finite_losses_with_expected_keys():
    agent = SACAgent(_cfg(), OBS_DIM, ACT_DIM, use_cost=True, seed=0)
    first = agent.update(_batch(), 0.0)
    second = agent.update(_batch(), 0.0)
    assert set(first) == {"loss_reward_critic", "loss_cost_critic"}
    assert set(second) == {"loss_reward_critic", "loss_cost_critic", "loss_actor"}
    assert all(np.isfinite(v) for v in second.values())


def test_nan_batch_raises():
    agent = SACAgent(_cfg(), OBS_DIM, ACT_DIM, use_cost=True, seed=0)
    batch = _batch()
    batch["obs"][0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        agent.update(batch, 0.0)


def test_act_shape_bounds_and_determinism():
    agent = SACAgent(_cfg(), OBS_DIM, ACT_DIM, use_cost=False, seed=0)
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    a1, a2 = agent.act(obs, deterministic=True), agent.act(obs, deterministic=True)
    assert a1.shape == (ACT_DIM,) and a1.dtype == np.float32
    assert np.array_equal(a1, a2) and np.abs(a1).max() <= 1.0


def test_seed_decides_initial_weights_and_noise_stream():
    cfg = _cfg()
    a = SACAgent(cfg, OBS_DIM, ACT_DIM, use_cost=False, seed=0)
    b = SACAgent(cfg, OBS_DIM, ACT_DIM, use_cost=False, seed=0)
    c = SACAgent(cfg, OBS_DIM, ACT_DIM, use_cost=False, seed=1)
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    assert torch.equal(_actor(a), _actor(b)) and not torch.equal(_actor(a), _actor(c))
    assert np.array_equal(a.act(obs), b.act(obs))


def test_state_dict_roundtrip_keeps_policy_and_update_count():
    cfg = _cfg()
    a = SACAgent(cfg, OBS_DIM, ACT_DIM, use_cost=True, seed=0)
    for _ in range(3):
        a.update(_batch(), 0.1)
    b = SACAgent(cfg, OBS_DIM, ACT_DIM, use_cost=True, seed=99)
    b.load_state_dict(a.state_dict())
    obs = np.ones(OBS_DIM, dtype=np.float32)
    assert np.array_equal(a.act(obs, deterministic=True), b.act(obs, deterministic=True))
    assert b.update_count == a.update_count == 3


def test_batch_shapes_are_checked():
    agent = SACAgent(_cfg(), OBS_DIM, ACT_DIM, use_cost=True, seed=0)
    for key in ("reward", "done", "cost"):
        batch = _batch()
        batch[key] = batch[key].unsqueeze(-1)  # (B, 1) statt (B,) würde still zu einer (B, B)-Matrix broadcasten
        with pytest.raises(ValueError):
            agent.update(batch, 0.0)


def test_lambda_must_be_finite_and_non_negative():
    agent = SACAgent(_cfg(), OBS_DIM, ACT_DIM, use_cost=True, seed=0)
    for bad in (-0.5, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            agent.update(_batch(), bad)


def test_state_dict_is_a_snapshot():
    agent = SACAgent(_cfg(), OBS_DIM, ACT_DIM, use_cost=False, seed=0)
    snapshot = agent.state_dict()
    before = snapshot["actor"]["net.0.weight"].clone()
    agent.update(_batch(), 0.0)
    agent.update(_batch(), 0.0)  # zweiter Aufruf ändert den Actor
    assert torch.equal(snapshot["actor"]["net.0.weight"], before)


def test_agent_leaves_global_rng_alone():
    torch.manual_seed(5)
    np.random.seed(5)
    torch_state, numpy_state = torch.get_rng_state(), np.random.get_state()[1].copy()
    agent = SACAgent(_cfg(), OBS_DIM, ACT_DIM, use_cost=True, seed=0)
    agent.act(np.zeros(OBS_DIM, dtype=np.float32))
    agent.update(_batch(), 0.1)
    agent.update(_batch(), 0.1)
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert np.array_equal(np.random.get_state()[1], numpy_state)


def test_actor_loss_divides_the_whole_loss_by_one_plus_lambda():
    cfg = _cfg()
    agent = SACAgent(cfg, OBS_DIM, ACT_DIM, use_cost=True, seed=0)
    obs = _batch()["obs"]
    state = agent._generator.get_state()
    loss = agent._actor_loss(obs, 3.0)
    generator = torch.Generator()
    generator.set_state(state)
    action, logp = agent.actor.sample(obs, False, generator)
    q = torch.min(agent.reward_critics[0](obs, action), agent.reward_critics[1](obs, action))
    expected = ((cfg.alpha * logp - q) + 3.0 * agent.cost_critic(obs, action)).mean() / 4.0
    assert torch.allclose(loss, expected)


def test_agents_with_a_wider_input_share_all_later_layers():
    cfg = _cfg()
    narrow = SACAgent(cfg, 60, ACT_DIM, use_cost=True, seed=3)
    wide = SACAgent(cfg, 61, ACT_DIM, use_cost=True, seed=3)
    pairs = [(narrow.actor, wide.actor), (narrow.reward_critics[0], wide.reward_critics[0]),
             (narrow.reward_critics[1], wide.reward_critics[1]), (narrow.cost_critic, wide.cost_critic)]
    for a, b in pairs:
        assert a.net[0].weight.shape != b.net[0].weight.shape
        for index in (2, 4):
            assert torch.equal(a.net[index].weight, b.net[index].weight)
