import math

import torch
from torch import nn

from chrl.agents.networks import GaussianActor, QNet, mlp


def _actor() -> GaussianActor:
    torch.manual_seed(0)
    return GaussianActor(obs_dim=5, act_dim=2, hidden=(16, 16))


def test_mlp_structure_and_init_bound():
    torch.manual_seed(0)
    net = mlp([4, 8, 3], "relu")
    layers = [m for m in net if isinstance(m, nn.Linear)]
    assert [(m.in_features, m.out_features) for m in layers] == [(4, 8), (8, 3)]
    assert isinstance(net[-1], nn.Linear)  # keine Aktivierung nach der letzten Schicht
    # kaiming_uniform_ mit a=sqrt(5) wie OmniSafe: Betrag der Gewichte höchstens 1/sqrt(fan_in)
    for m in layers:
        assert m.weight.abs().max().item() <= 1 / math.sqrt(m.in_features) + 1e-6


def test_actor_action_bounds_and_shapes():
    actor, obs = _actor(), torch.randn(32, 5)
    action, logp = actor.sample(obs)
    assert action.shape == (32, 2) and logp.shape == (32,)
    assert action.abs().max().item() <= 1.0
    assert torch.isfinite(logp).all()


def test_deterministic_is_tanh_of_mean_and_repeatable():
    actor, obs = _actor(), torch.randn(8, 5)
    a1, _ = actor.sample(obs, deterministic=True)
    a2, _ = actor.sample(obs, deterministic=True)
    assert torch.equal(a1, a2)
    assert torch.allclose(a1, torch.tanh(actor.net(obs)[:, :2]))


def test_log_prob_matches_sample_logp():
    actor, obs = _actor(), torch.randn(64, 5)
    action, logp = actor.sample(obs)
    assert torch.allclose(actor.log_prob(obs, action), logp, atol=1e-3)


def test_log_prob_finite_at_boundary():
    actor, obs = _actor(), torch.randn(4, 5)
    action = torch.tensor([[1.0, -1.0]] * 4)
    assert torch.isfinite(actor.log_prob(obs, action)).all()


def test_sample_with_generator_is_reproducible_and_leaves_global_rng_alone():
    actor, obs = _actor(), torch.randn(8, 5)
    first, second = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
    torch.manual_seed(123)
    state = torch.get_rng_state()
    a1, _ = actor.sample(obs, generator=first)
    assert torch.equal(torch.get_rng_state(), state)
    a2, _ = actor.sample(obs, generator=second)
    assert torch.equal(a1, a2)


def test_qnet_output_shape():
    torch.manual_seed(0)
    q = QNet(obs_dim=5, act_dim=2, hidden=(16, 16))
    assert q(torch.randn(32, 5), torch.randn(32, 2)).shape == (32,)
