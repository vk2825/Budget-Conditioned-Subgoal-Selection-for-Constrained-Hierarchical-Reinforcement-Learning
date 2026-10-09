import numpy as np
import pytest
import torch

from chrl.agents.replay import ReplayBuffer


def _scalar_buffer(capacity: int, seed: int = 0) -> ReplayBuffer:
    return ReplayBuffer(capacity, {"x": ()}, seed)


def test_wraparound_keeps_newest():
    buf = _scalar_buffer(4)
    for value in range(6):
        buf.add(x=float(value))
    assert len(buf) == 4
    assert set(buf.sample(500)["x"].tolist()) == {2.0, 3.0, 4.0, 5.0}


def test_sample_only_filled_region():
    buf = _scalar_buffer(10)
    buf.add(x=7.0)
    buf.add(x=8.0)
    assert set(buf.sample(100)["x"].tolist()) <= {7.0, 8.0}


def test_same_seed_same_samples():
    a, b = _scalar_buffer(8, seed=3), _scalar_buffer(8, seed=3)
    for value in range(8):
        a.add(x=float(value))
        b.add(x=float(value))
    assert torch.equal(a.sample(16)["x"], b.sample(16)["x"])


def test_extra_or_missing_field_raises():
    buf = ReplayBuffer(4, {"x": (), "y": (2,)}, 0)
    with pytest.raises(KeyError):
        buf.add(x=1.0)
    with pytest.raises(KeyError):
        buf.add(x=1.0, y=np.zeros(2), z=0.0)


def test_sample_shapes_and_dtype():
    buf = ReplayBuffer(4, {"x": (), "obs": (3,)}, 0)
    buf.add(x=1.0, obs=np.ones(3))
    batch = buf.sample(5)
    assert batch["x"].shape == (5,) and batch["obs"].shape == (5, 3)
    assert batch["obs"].dtype == torch.float32


def test_sampling_from_empty_buffer_raises():
    with pytest.raises(ValueError):
        _scalar_buffer(4).sample(1)


def test_add_rejects_wrong_shape_and_nonfinite_values():
    buf = ReplayBuffer(4, {"x": (), "obs": (3,)}, 0)
    with pytest.raises(ValueError):
        buf.add(x=1.0, obs=1.0)  # Skalar würde sonst still in das Vektorfeld broadcasten
    with pytest.raises(ValueError):
        buf.add(x=1.0, obs=np.ones(2))
    with pytest.raises(ValueError):
        buf.add(x=float("nan"), obs=np.ones(3))
    assert len(buf) == 0
