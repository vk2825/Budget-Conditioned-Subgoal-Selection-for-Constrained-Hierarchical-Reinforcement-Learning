import sys
import types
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
    """6-Tupel-Schnittstelle wie PoseBudgetWrapper, Episode endet nach `episode_len` Schritten durch Zeitlimit.

    `action_reward`: Belohnung hängt von der Aktion ab (sonst wären Läufe verschiedener Seeds nicht zu unterscheiden).
    `reward_grows`: Belohnung je Schritt ist die laufende Nummer der Episode (1, 2, 3, ...).
    """

    observation_space, action_space = _Space(OBS_DIM), _Space(ACT_DIM)

    def __init__(self, episode_len=5, terminate_at=None, reward=1.0, cost=0.0, nan_at_total_step=None,
                 action_reward=False, reward_grows=False):
        self.episode_len, self.terminate_at, self.reward, self.cost = episode_len, terminate_at, reward, cost
        self.nan_at, self.action_reward, self.reward_grows = nan_at_total_step, action_reward, reward_grows
        self.t, self.total, self.episodes = 0, 0, 0

    def reset(self, seed=None, options=None):
        self.t = 0
        self.episodes += 1
        return np.zeros(OBS_DIM, dtype=np.float32), {}

    def step(self, action):
        self.t += 1
        self.total += 1
        obs = np.full(OBS_DIM, 0.1 * self.t, dtype=np.float32)
        if self.total == self.nan_at:
            obs[0] = np.nan
        reward = -float(np.abs(action).sum()) if self.action_reward else self.reward
        if self.reward_grows:
            reward = float(self.episodes)
        return obs, reward, self.cost, self.t == self.terminate_at, self.t >= self.episode_len, {}


def _cfg(**overrides):
    base = dict(hidden_sizes=[8, 8], batch_size=8, buffer_size=200, start_learning_steps=5, steps_per_epoch=20,
                warmup_steps=40, lambda_lr=1e-3)
    return load_agent_config(CONFIGS / "agent_sac_lag.yaml", {**base, **overrides})


def _run(tmp_path, env, steps=100, budget=1.0, seed=0, allow_unconstrained=False, **cfg_overrides):
    buf = ReplayBuffer(200, FIELDS, 0)
    summary = train_flat(_cfg(**cfg_overrides), env, steps, tmp_path, seed=seed, budget=budget, buffer=buf,
                         allow_unconstrained=allow_unconstrained)
    return summary, pd.read_csv(tmp_path / "progress.csv"), buf


def test_truncation_keeps_bootstrap_but_termination_does_not(tmp_path):
    _, _, buf = _run(tmp_path, FakeEnv(episode_len=4), steps=40, allow_unconstrained=True)
    assert set(buf.sample(500)["done"].tolist()) == {0.0}
    _, _, buf = _run(tmp_path / "b", FakeEnv(episode_len=4, terminate_at=3), steps=40, allow_unconstrained=True)
    assert set(buf.sample(500)["done"].tolist()) == {0.0, 1.0}


def test_termination_together_with_truncation_still_bootstraps(tmp_path):
    # Wie OmniSafe: done = terminated und nicht truncated
    _, _, buf = _run(tmp_path, FakeEnv(episode_len=4, terminate_at=4), steps=40, allow_unconstrained=True)
    assert set(buf.sample(500)["done"].tolist()) == {0.0}


def test_multiplier_not_updated_without_finished_episode(tmp_path):
    # Die Episode ist länger als der ganze Lauf: Jc ist undefiniert, der Multiplikator darf sich nicht bewegen,
    # und die Zahl der Updates in der CSV macht das sichtbar.
    _, rows, _ = _run(tmp_path, FakeEnv(episode_len=10_000, cost=1.0), steps=100)
    assert (rows["Metrics/LagrangeMultiplier"] == 0.0).all() and (rows["Metrics/LagrangeUpdates"] == 0).all()


def test_multiplier_waits_for_warmup_with_strict_epoch_comparison(tmp_path):
    # warmup_steps 40 und Epoche 20 ergeben warmup_epochs = 2; wie OmniSafe (epoch > warmup_epochs) beginnt das
    # Update erst in Epoche 3 (Index ab 0), also nach 60 Schritten.
    _, rows, _ = _run(tmp_path, FakeEnv(episode_len=5, cost=1.0), steps=100, budget=1.0)
    multiplier = rows["Metrics/LagrangeMultiplier"].tolist()
    assert multiplier[:3] == [0.0, 0.0, 0.0] and multiplier[3] > 0.0 and multiplier[4] > multiplier[3]
    assert rows["Metrics/LagrangeUpdates"].tolist() == [0, 0, 0, 20, 20]


def test_run_that_could_never_update_the_multiplier_is_rejected(tmp_path):
    # 60 Schritte = Epochen 0 bis 2, aber ab Epoche 3 beginnt erst das Update: der Lauf wäre still ungebunden.
    with pytest.raises(ValueError, match="Multiplikator"):
        _run(tmp_path, FakeEnv(), steps=60)
    _run(tmp_path, FakeEnv(), steps=60, allow_unconstrained=True)


def test_warmup_must_be_a_multiple_of_the_epoch_and_steps_positive(tmp_path):
    with pytest.raises(ValueError):
        _run(tmp_path, FakeEnv(), steps=100, warmup_steps=30)
    with pytest.raises(ValueError):
        _run(tmp_path, FakeEnv(), steps=0)


def test_progress_columns_and_window_semantics_match_omnisafe(tmp_path):
    _, rows, _ = _run(tmp_path, FakeEnv(episode_len=5, reward=1.0, cost=0.5), steps=60, allow_unconstrained=True)
    assert {"TotalEnvSteps", "Time/Total", "Train/Epoch", "Metrics/EpRet", "Metrics/EpCost",
            "Metrics/EpLen", "Metrics/LagrangeMultiplier"} <= set(rows.columns)
    assert rows["TotalEnvSteps"].tolist() == [20, 40, 60] and rows["Train/Epoch"].tolist() == [0, 1, 2]
    assert rows["Metrics/EpRet"].tolist() == [5.0] * 3 and rows["Metrics/EpCost"].tolist() == [2.5] * 3


def test_window_covers_the_last_episodes_across_epochs_not_the_epoch(tmp_path):
    # Episode k liefert Return 5k. Fenster der Länge 2: Epoche 0 (Episoden 1 bis 4) -> Mittel aus 15 und 20,
    # Epoche 1 (Episoden 5 bis 8) -> Mittel aus 35 und 40.
    _, rows, _ = _run(tmp_path, FakeEnv(episode_len=5, reward_grows=True), steps=40, cost_window=2,
                      allow_unconstrained=True)
    assert rows["Metrics/EpRet"].tolist() == [17.5, 37.5]


def test_episode_straddling_an_epoch_boundary_is_logged_in_the_epoch_it_ends(tmp_path):
    _, rows, _ = _run(tmp_path, FakeEnv(episode_len=30), steps=60, allow_unconstrained=True)
    assert rows["Metrics/EpRet"].isna().tolist() == [True, False, False]
    assert rows["Metrics/EpLen"].tolist()[1:] == [30.0, 30.0]


def test_summary_passes_validate_summary(tmp_path):
    summary, _, _ = _run(tmp_path, FakeEnv(episode_len=5, cost=0.2), steps=100)
    assert validate_summary(summary, expected_steps=100) == []


def test_nonfinite_observation_aborts(tmp_path):
    with pytest.raises(FloatingPointError):
        _run(tmp_path, FakeEnv(nan_at_total_step=7), steps=100)


def test_steps_must_fill_whole_epochs(tmp_path):
    with pytest.raises(ValueError):
        _run(tmp_path, FakeEnv(), steps=30)


def test_same_seed_reproduces_the_run_and_another_seed_differs(tmp_path):
    kwargs = dict(env_factory=lambda: FakeEnv(episode_len=5, cost=1.0, action_reward=True))
    columns = ["Metrics/EpRet", "Metrics/EpCost", "Metrics/LagrangeMultiplier", "Loss/Loss_reward_critic", "Loss/Loss_pi"]
    runs = {}
    for name, seed in (("a", 0), ("b", 0), ("c", 1)):
        runs[name] = _run(tmp_path / name, kwargs["env_factory"](), steps=100, seed=seed)[1][columns]
    assert runs["a"].equals(runs["b"])
    assert not runs["a"].equals(runs["c"])


def test_progress_writer_writes_each_row_immediately_with_one_header(tmp_path):
    path = tmp_path / "progress.csv"
    with ProgressWriter(path, wandb_cfg=None) as writer:
        writer.write_epoch({"a": 1.0, "b": 2.0})
        assert path.read_text(encoding="utf-8").splitlines() == ["a,b", "1.0,2.0"]
        writer.write_epoch({"a": 3.0, "b": 4.0})
        assert path.read_text(encoding="utf-8").splitlines() == ["a,b", "1.0,2.0", "3.0,4.0"]


_WANDB = {"enabled": True, "project": "p", "entity": "e"}


def test_wandb_run_is_finished_with_failure_code_when_the_loop_raises(tmp_path, monkeypatch):
    calls = {"logged": []}

    class FakeRun:
        def log(self, row, step=None):
            calls["logged"].append(step)

        def finish(self, exit_code=0):
            calls["exit_code"] = exit_code

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(init=lambda **kwargs: FakeRun()))
    with pytest.raises(RuntimeError):
        with ProgressWriter(tmp_path / "progress.csv", _WANDB) as writer:
            writer.write_epoch({"Train/Epoch": 0, "x": 1.0})
            raise RuntimeError("boom")
    assert calls == {"logged": [0], "exit_code": 1}


def test_no_csv_file_is_left_behind_when_wandb_init_fails(tmp_path, monkeypatch):
    def broken_init(**kwargs):
        raise RuntimeError("no network")

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(init=broken_init))
    with pytest.raises(RuntimeError):
        ProgressWriter(tmp_path / "progress.csv", _WANDB)
    assert not (tmp_path / "progress.csv").exists()
