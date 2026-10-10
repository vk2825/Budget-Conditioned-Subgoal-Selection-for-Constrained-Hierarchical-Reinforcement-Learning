from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chrl.agents.config import load_agent_config
from chrl.agents.replay import ReplayBuffer
from chrl.omni.runner import validate_summary
from chrl.train.flat import train_flat
from chrl.train.logging import ProgressWriter

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
OBS_DIM, ACT_DIM = 3, 2
FIELDS = {"obs": (OBS_DIM,), "act": (ACT_DIM,), "reward": (), "cost": (), "done": (), "next_obs": (OBS_DIM,)}


class _Space:
    def __init__(self, dim):
        self.shape = (dim,)


class FakeEnv:
    """6-Tupel-Schnittstelle wie PoseBudgetWrapper, Episode endet nach `episode_len` Schritten durch Zeitlimit."""

    observation_space, action_space = _Space(OBS_DIM), _Space(ACT_DIM)

    def __init__(self, episode_len=5, terminate_at=None, reward=1.0, cost=0.0, nan_at_total_step=None):
        self.episode_len, self.terminate_at, self.reward, self.cost = episode_len, terminate_at, reward, cost
        self.nan_at, self.t, self.total = nan_at_total_step, 0, 0

    def reset(self, seed=None, options=None):
        self.t = 0
        return np.zeros(OBS_DIM, dtype=np.float32), {}

    def step(self, action):
        self.t += 1
        self.total += 1
        obs = np.full(OBS_DIM, 0.1 * self.t, dtype=np.float32)
        if self.total == self.nan_at:
            obs[0] = np.nan
        return obs, self.reward, self.cost, self.t == self.terminate_at, self.t >= self.episode_len, {}


def _cfg(**overrides):
    base = dict(hidden_sizes=[8, 8], batch_size=8, buffer_size=200, start_learning_steps=5, steps_per_epoch=20,
                warmup_steps=40, lambda_lr=1e-3)
    return load_agent_config(CONFIGS / "agent_sac_lag.yaml", {**base, **overrides})


def _run(tmp_path, env, steps=100, budget=1.0, **cfg_overrides):
    buf = ReplayBuffer(200, FIELDS, 0)
    summary = train_flat(_cfg(**cfg_overrides), env, steps, tmp_path, seed=0, budget=budget, buffer=buf)
    return summary, pd.read_csv(tmp_path / "progress.csv"), buf


def test_truncation_keeps_bootstrap_but_termination_does_not(tmp_path):
    _, _, buf = _run(tmp_path, FakeEnv(episode_len=4), steps=40)
    assert set(buf.sample(500)["done"].tolist()) == {0.0}
    _, _, buf = _run(tmp_path / "b", FakeEnv(episode_len=4, terminate_at=3), steps=40)
    assert set(buf.sample(500)["done"].tolist()) == {0.0, 1.0}


def test_multiplier_not_updated_without_finished_episode(tmp_path):
    # Die Episode ist länger als der ganze Lauf: Jc ist undefiniert, der Multiplikator darf sich nicht bewegen.
    _, rows, _ = _run(tmp_path, FakeEnv(episode_len=10_000, cost=1.0), steps=100)
    assert (rows["Metrics/LagrangeMultiplier"] == 0.0).all()


def test_multiplier_waits_for_warmup_with_strict_epoch_comparison(tmp_path):
    # warmup_steps 40 und Epoche 20 ergeben warmup_epochs = 2; wie OmniSafe (epoch > warmup_epochs) beginnt das
    # Update erst in Epoche 3 (Index ab 0), also nach 60 Schritten.
    _, rows, _ = _run(tmp_path, FakeEnv(episode_len=5, cost=1.0), steps=100, budget=1.0)
    multiplier = rows["Metrics/LagrangeMultiplier"].tolist()
    assert multiplier[:3] == [0.0, 0.0, 0.0] and multiplier[3] > 0.0 and multiplier[4] > multiplier[3]


def test_progress_columns_and_window_semantics_match_omnisafe(tmp_path):
    _, rows, _ = _run(tmp_path, FakeEnv(episode_len=5, reward=1.0, cost=0.5), steps=60)
    assert {"TotalEnvSteps", "Time/Total", "Train/Epoch", "Metrics/EpRet", "Metrics/EpCost",
            "Metrics/EpLen", "Metrics/LagrangeMultiplier"} <= set(rows.columns)
    assert rows["TotalEnvSteps"].tolist() == [20, 40, 60] and rows["Train/Epoch"].tolist() == [0, 1, 2]
    assert rows["Metrics/EpRet"].tolist() == [5.0] * 3  # Mittel der letzten Episoden, nicht der letzte Schritt
    assert rows["Metrics/EpCost"].tolist() == [2.5] * 3


def test_summary_passes_validate_summary(tmp_path):
    summary, _, _ = _run(tmp_path, FakeEnv(episode_len=5, cost=0.2), steps=100)
    assert validate_summary(summary, expected_steps=100) == []


def test_nonfinite_observation_aborts(tmp_path):
    with pytest.raises(FloatingPointError):
        _run(tmp_path, FakeEnv(nan_at_total_step=7), steps=100)


def test_steps_must_fill_whole_epochs(tmp_path):
    with pytest.raises(ValueError):
        _run(tmp_path, FakeEnv(), steps=30)


def test_same_seed_reproduces_the_run(tmp_path):
    _, a, _ = _run(tmp_path / "a", FakeEnv(episode_len=5, cost=1.0), steps=100)
    _, b, _ = _run(tmp_path / "b", FakeEnv(episode_len=5, cost=1.0), steps=100)
    columns = ["Metrics/EpRet", "Metrics/EpCost", "Metrics/LagrangeMultiplier"]
    assert a[columns].equals(b[columns])


def test_progress_writer_writes_each_row_immediately_with_one_header(tmp_path):
    path = tmp_path / "progress.csv"
    writer = ProgressWriter(path, wandb_cfg=None)
    writer.write_epoch({"a": 1.0, "b": 2.0})
    assert path.read_text(encoding="utf-8").splitlines() == ["a,b", "1.0,2.0"]
    writer.write_epoch({"a": 3.0, "b": 4.0})
    assert path.read_text(encoding="utf-8").splitlines() == ["a,b", "1.0,2.0", "3.0,4.0"]
