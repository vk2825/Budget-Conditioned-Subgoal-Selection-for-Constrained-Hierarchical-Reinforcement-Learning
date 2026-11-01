from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import chrl.train.hiro as hiro_module
from chrl.agents.config import load_agent_config
from chrl.agents.replay import ReplayBuffer
from chrl.hiro.agent import HiroAgent
from chrl.hiro.config import load_hiro_config
from chrl.omni.runner import validate_summary
from chrl.train.hiro import train_hiro

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
OBS_DIM = 3
K = 5
HIRO = load_hiro_config(CONFIGS / "hiro.yaml", {"k": K, "relabel_candidates": 2})


class _Space:
    def __init__(self, dim):
        self.shape = (dim,)


class FakeHiroEnv:
    """Schnittstelle wie PoseBudgetWrapper (6-Tupel, `info` mit Pose und Restbudget). Position wandert um 0.1·Aktion."""

    observation_space, action_space = _Space(OBS_DIM), _Space(2)

    def __init__(self, budget=25.0, episode_len=10, cost=0.0, reward=1.0, terminate_at=None, nan_at_total_step=None,
                 action_reward=False, track_budget=True):
        self.track_budget, self.reset_seeds = track_budget, []
        self.budget, self.episode_len, self.cost, self.reward = budget, episode_len, cost, reward
        self.terminate_at, self.nan_at, self.action_reward = terminate_at, nan_at_total_step, action_reward
        self.t = self.total = 0
        self.pos, self.remaining = np.zeros(2), budget

    def _obs(self, nan=False):
        obs = np.array([self.pos[0], self.pos[1], 0.1 * self.t], dtype=np.float32)
        if nan:
            obs[0] = np.nan
        return obs

    def _info(self):
        return {"pose": (float(self.pos[0]), float(self.pos[1]), 0.0), "budget_remaining": self.remaining}

    def reset(self, seed=None, options=None):
        self.reset_seeds.append(seed)
        self.t, self.pos, self.remaining = 0, np.zeros(2), self.budget
        return self._obs(), self._info()

    def step(self, action):
        self.t += 1
        self.total += 1
        self.pos = self.pos + 0.1 * np.clip(np.asarray(action), -1, 1)
        self.remaining -= self.cost if self.track_budget else 0.0
        reward = -float(np.abs(action).sum()) if self.action_reward else self.reward
        return (self._obs(self.total == self.nan_at), reward, self.cost, self.t == self.terminate_at,
                self.t >= self.episode_len, self._info())


def _cfg(**overrides):
    base = dict(hidden_sizes=[8, 8], batch_size=8, buffer_size=400, start_learning_steps=5, steps_per_epoch=20,
                warmup_steps=40, lambda_lr=1e-3)
    return load_agent_config(CONFIGS / "agent_sac_lag.yaml", {**base, **overrides})


def _buffers(use_budget, seed=0, cfg=None):
    cfg = cfg or _cfg()
    high_dim = OBS_DIM + int(use_budget)
    low = ReplayBuffer(cfg.buffer_size, {"obs": (OBS_DIM + 2,), "act": (2,), "reward": (), "done": (),
                                         "next_obs": (OBS_DIM + 2,)}, seed)
    high = ReplayBuffer(cfg.buffer_size // K, {
        "obs": (high_dim,), "act": (2,), "reward": (), "cost": (), "done": (), "next_obs": (high_dim,),
        "seg_obs": (K + 1, OBS_DIM), "seg_acts": (K, 2), "seg_poses": (K + 1, 3), "goal0": (2,), "valid_len": ()}, seed)
    return low, high


def _run(tmp_path, env, steps=100, use_budget=True, seed=0, budget=1.0, allow_unconstrained=False, hiro=HIRO,
         episode_len=10, **cfg_overrides):
    env.budget = env.remaining = budget  # Umgebung und Training nutzen dasselbe Budget, wie im echten Wrapper
    low, high = _buffers(use_budget, seed, _cfg(**cfg_overrides))
    summary = train_hiro(_cfg(**cfg_overrides), hiro, env, steps, tmp_path, seed=seed, budget=budget,
                         use_budget=use_budget, episode_len=episode_len, low_buffer=low, high_buffer=high,
                         allow_unconstrained=allow_unconstrained)
    return summary, pd.read_csv(tmp_path / "progress.csv"), low, high


def test_random_phase_low_data_is_identical_with_and_without_the_budget_input(tmp_path):
    kwargs = dict(steps=20, start_learning_steps=100, allow_unconstrained=True)  # nur Zufallsphase
    _, _, low_a, _ = _run(tmp_path / "a", FakeHiroEnv(cost=1.0), use_budget=False, **kwargs)
    _, _, low_b, _ = _run(tmp_path / "b", FakeHiroEnv(cost=1.0), use_budget=True, **kwargs)
    a, b = low_a.sample(500), low_b.sample(500)
    assert all(torch.equal(a[key], b[key]) for key in a) and len(low_a) == len(low_b) == 20


def test_budget_reaches_the_high_level_buffer_scaled_by_B_and_only_for_chrl(tmp_path):
    kwargs = dict(steps=20, start_learning_steps=100, allow_unconstrained=True, budget=25.0)
    _, _, _, chrl = _run(tmp_path / "a", FakeHiroEnv(cost=2.0), use_budget=True, **kwargs)
    _, _, _, baseline = _run(tmp_path / "b", FakeHiroEnv(cost=2.0), use_budget=False, **kwargs)
    batch = chrl.sample(200)
    assert batch["obs"].shape[1] == OBS_DIM + 1 and baseline.sample(5)["obs"].shape[1] == OBS_DIM
    assert {round(float(x), 4) for x in batch["obs"][:, -1]} == {1.0, 0.6}  # 25 -> 15 nach einem Segment mit Kosten 2
    assert {round(float(x), 4) for x in batch["next_obs"][:, -1]} == {0.6, 0.2}


def test_relabel_gets_the_current_low_actor_and_its_goals_reach_the_high_level_update(tmp_path, monkeypatch):
    calls, batches = [], []
    real_relabel = hiro_module.relabel_arrays

    def spy_relabel(low_actor, *args, **kwargs):
        goals = real_relabel(low_actor, *args, **kwargs)
        calls.append((low_actor, goals))
        return goals

    monkeypatch.setattr(hiro_module, "relabel_arrays", spy_relabel)
    agent = HiroAgent(_cfg(), HIRO, OBS_DIM, use_budget=True, seed=0)
    real_update = agent.high.update

    def spy_update(batch, lam):
        batches.append(batch["act"].clone())
        return real_update(batch, lam)

    monkeypatch.setattr(agent.high, "update", spy_update)
    low, high = _buffers(True)
    train_hiro(_cfg(), HIRO, FakeHiroEnv(cost=1.0, budget=1.0), 100, tmp_path, seed=0, budget=1.0, use_budget=True, episode_len=10,
               agent=agent, low_buffer=low, high_buffer=high)
    assert calls and all(actor is agent.low.actor for actor, _ in calls)
    assert torch.allclose(batches[0], torch.as_tensor(calls[0][1] / HIRO.goal_scale, dtype=torch.float32))


def test_multiplier_uses_the_scaled_learning_rate_and_waits_for_warmup(tmp_path):
    _, rows, _, _ = _run(tmp_path, FakeHiroEnv(cost=1.0), steps=100, budget=1.0)
    assert rows["Metrics/LagrangeUpdates"].tolist() == [0, 0, 0, 4, 4]  # vier Segmente je Epoche, Update erst ab Epoche 3
    lr_high = _cfg().lambda_lr * K
    assert rows["Metrics/LagrangeMultiplier"][3] == pytest.approx(lr_high * (1 + 2 + 3 + 4) / 4, rel=1e-3)


def test_progress_has_hierarchy_and_omnisafe_columns(tmp_path):
    summary, rows, _, _ = _run(tmp_path, FakeHiroEnv(cost=0.2, reward=1.0), steps=100)
    assert {"TotalEnvSteps", "Time/Total", "Train/Epoch", "Metrics/EpRet", "Metrics/EpCost", "Metrics/EpLen",
            "Metrics/LagrangeMultiplier", "Metrics/LagrangeUpdates", "Hi/GoalDist", "Lo/IntrinsicRet",
            "Lo/ReachRate", "Hi/CostCriticLoss", "Hi/RelabelChanged"} <= set(rows.columns)
    assert rows["TotalEnvSteps"].tolist() == [20, 40, 60, 80, 100]
    assert rows["Metrics/EpRet"].iloc[-1] == pytest.approx(10.0) and rows["Metrics/EpLen"].iloc[-1] == pytest.approx(10.0)
    assert rows["Hi/GoalDist"].between(0, HIRO.goal_scale * 2 ** 0.5 + 1e-9).all()
    assert rows["Lo/ReachRate"].between(0, 1).all() and rows["Hi/RelabelChanged"].dropna().between(0, 1).all()
    assert rows["Hi/RelabelChanged"].notna().any()  # nach der Zufallsphase wird neu zugeordnet und gezaehlt
    assert validate_summary(summary, expected_steps=100) == []


def test_terminated_segment_ends_the_episode_and_marks_done(tmp_path):
    _, rows, _, high = _run(tmp_path, FakeHiroEnv(terminate_at=7), steps=100, allow_unconstrained=True)
    assert set(high.sample(500)["done"].tolist()) == {0.0, 1.0}
    assert rows["Metrics/EpLen"].iloc[-1] == pytest.approx(7.0)


def test_time_limit_resets_the_episode_and_does_not_mark_done(tmp_path):
    _, rows, _, high = _run(tmp_path, FakeHiroEnv(episode_len=10), steps=100)
    assert set(high.sample(500)["done"].tolist()) == {0.0}
    assert rows["Metrics/EpLen"].iloc[-1] == pytest.approx(10.0)


def test_nonfinite_observation_aborts(tmp_path):
    with pytest.raises(FloatingPointError):
        _run(tmp_path, FakeHiroEnv(nan_at_total_step=7))


def test_schedule_errors_are_raised_before_training(tmp_path):
    with pytest.raises(ValueError):  # k teilt die Episodenlänge nicht
        _run(tmp_path, FakeHiroEnv(), hiro=load_hiro_config(CONFIGS / "hiro.yaml", {"k": 3}))
    with pytest.raises(ValueError):  # k teilt die Epochengröße nicht
        _run(tmp_path, FakeHiroEnv(episode_len=16), episode_len=16, hiro=load_hiro_config(CONFIGS / "hiro.yaml", {"k": 8}))
    with pytest.raises(ValueError, match="Multiplikator"):  # Lauf könnte den Multiplikator nie aktualisieren
        _run(tmp_path, FakeHiroEnv(), steps=60)


def test_same_seed_reproduces_the_run_and_another_seed_differs(tmp_path):
    columns = ["Metrics/EpRet", "Metrics/EpCost", "Metrics/LagrangeMultiplier", "Hi/CostCriticLoss", "Lo/ReachRate"]
    runs = {}
    for name, seed in (("a", 0), ("b", 0), ("c", 1)):
        env = FakeHiroEnv(cost=1.0, action_reward=True)
        runs[name] = _run(tmp_path / name, env, seed=seed)[1][columns]
    assert runs["a"].equals(runs["b"]) and not runs["a"].equals(runs["c"])


def test_goals_use_the_whole_square_and_the_stored_action_is_the_raw_action(tmp_path):
    # Zufallsphase: gleichverteilte Aktionen im Quadrat, auch in den Ecken (Norm > 1), nichts wird abgeschnitten.
    _, _, _, high = _run(tmp_path, FakeHiroEnv(), steps=100, start_learning_steps=100, allow_unconstrained=True)
    batch = high.sample(500)
    assert (torch.linalg.norm(batch["act"], dim=1) > 1.0).any()
    assert torch.allclose(batch["act"] * HIRO.goal_scale, batch["goal0"], atol=1e-6)


def test_episode_resets_are_seeded_per_episode_and_identically_for_both_systems(tmp_path):
    seeds = {}
    for use_budget in (False, True):
        env = FakeHiroEnv(cost=1.0)
        _run(tmp_path / str(use_budget), env, use_budget=use_budget)
        seeds[use_budget] = env.reset_seeds
    assert seeds[False] == seeds[True]
    assert None not in seeds[True] and len(set(seeds[True])) == len(seeds[True]) > 5


def test_inconsistent_budget_tracking_aborts(tmp_path):
    with pytest.raises(RuntimeError, match="Restbudget"):
        _run(tmp_path, FakeHiroEnv(cost=1.0, track_budget=False), steps=100)


def _overshoot_hiro(frac=0.2, **extra):
    return load_hiro_config(CONFIGS / "hiro.yaml", {"k": K, "relabel_candidates": 2, "cost_signal": "overshoot",
                                                    "overshoot_limit_frac": frac, **extra})


def test_train_hiro_overshoot_buffer(tmp_path):
    # B = 1, Kosten 1 je Schritt, zwei Segmente je Episode (k = 5): Kosten 5 und 5, Ueberschreitung 4 und 5 (Summe 9 = 10 - 1).
    _, rows, _, expected = _run(tmp_path / "e", FakeHiroEnv(cost=1.0), steps=100, budget=1.0)
    _, rows_over, _, over = _run(tmp_path / "o", FakeHiroEnv(cost=1.0), steps=100, budget=1.0, hiro=_overshoot_hiro())
    assert set(expected.sample(500)["cost"].tolist()) == {5.0}
    assert set(over.sample(500)["cost"].tolist()) == {4.0, 5.0}
    # Metrics/EpCost bleibt der echte Episodenkostenwert, nur das Lernsignal wechselt
    assert rows_over["Metrics/EpCost"].iloc[-1] == pytest.approx(10.0)
    assert rows_over["Metrics/EpOvershoot"].iloc[-1] == pytest.approx(9.0)
    assert "Metrics/EpOvershoot" not in rows.columns  # Modus expected: Spalten wie bisher


def test_overshoot_buffer_uses_the_true_budget_with_a_floor(tmp_path):
    hiro = _overshoot_hiro(budget_floor=-1.0)
    _, _, _, over = _run(tmp_path, FakeHiroEnv(cost=1.0), steps=100, budget=1.0, hiro=hiro)
    assert set(over.sample(500)["cost"].tolist()) == {4.0, 5.0}  # nicht durch die Untergrenze der Eingabe verfaelscht


def test_overshoot_summary_has_final_overshoot_only_in_that_mode(tmp_path):
    expected, _, _, _ = _run(tmp_path / "e", FakeHiroEnv(cost=1.0), steps=100, budget=1.0)
    over, _, _, _ = _run(tmp_path / "o", FakeHiroEnv(cost=1.0), steps=100, budget=1.0, hiro=_overshoot_hiro())
    assert "final_overshoot" not in expected
    assert over["final_overshoot"] == pytest.approx(9.0)


class _RecordingMultiplier(hiro_module.LagrangeMultiplier):
    calls: list = []

    def update(self, episode_cost, limit):
        type(self).calls.append((episode_cost, limit))
        super().update(episode_cost, limit)


def test_overshoot_mode_updates_the_multiplier_with_overshoot_against_the_scaled_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(hiro_module, "LagrangeMultiplier", _RecordingMultiplier)
    # B = 0.4, Kosten 0.05 je Schritt: Episodenkosten 0.5 (ueber B), Ueberschreitung 0.1, Grenze 0.5 * 0.4 = 0.2.
    _RecordingMultiplier.calls = []
    _run(tmp_path / "o", FakeHiroEnv(cost=0.05), steps=100, budget=0.4, hiro=_overshoot_hiro(frac=0.5))
    assert _RecordingMultiplier.calls
    assert all(value == pytest.approx(0.1) and limit == pytest.approx(0.2) for value, limit in _RecordingMultiplier.calls)
    _RecordingMultiplier.calls = []
    _run(tmp_path / "e", FakeHiroEnv(cost=0.05), steps=100, budget=0.4)
    assert _RecordingMultiplier.calls
    assert all(value == pytest.approx(0.5) and limit == pytest.approx(0.4) for value, limit in _RecordingMultiplier.calls)
