import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from chrl.agents.config import load_agent_config
from chrl.analysis.hierarchy_checks import check_rule, low_level_success, measure_low_level
from chrl.hiro.agent import HiroAgent
from chrl.hiro.config import load_hiro_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
OBS_DIM = 4


class _Space:
    def __init__(self, shape):
        self.shape = shape


class FakeEnv:
    """Wie PoseBudgetWrapper: Position wandert um 0.1·Aktion, keine Drehung, `reset(seed=...)` gibt (obs, info)."""

    observation_space = _Space((OBS_DIM,))
    action_space = _Space((2,))

    def __init__(self):
        self.pos, self.t, self.remaining, self.reset_seeds, self.closed = np.zeros(2), 0, 25.0, [], False

    def reset(self, seed=None):
        self.reset_seeds.append(seed)
        self.pos, self.t, self.remaining = np.zeros(2), 0, 25.0
        return np.zeros(OBS_DIM), {"pose": (0.0, 0.0, 0.0), "budget_remaining": self.remaining}

    def step(self, action):
        self.t += 1
        self.pos = self.pos + 0.1 * np.asarray(action)
        info = {"pose": (float(self.pos[0]), float(self.pos[1]), 0.0), "budget_remaining": self.remaining}
        return np.zeros(OBS_DIM), 0.0, 0.0, False, False, info

    def close(self):
        self.closed = True


class DrivesToGoal:
    """Fährt den Rest-Offset im ersten Schritt vollständig ab (Position bewegt sich um 0.1·Aktion)."""

    def act(self, obs, deterministic=False):
        return 10.0 * np.asarray(obs[-2:])


class Random:
    def __init__(self):
        self.rng = np.random.default_rng(0)

    def act(self, obs, deterministic=False):
        return self.rng.uniform(-1.0, 1.0, size=2)


class Standing:
    def __init__(self):
        self.deterministic_flags = []

    def act(self, obs, deterministic=False):
        self.deterministic_flags.append(deterministic)
        return np.zeros(2)


def _measure(agent, distances=(0.5, 1.0, 2.0), n_goals=20, seed=0, **kwargs):
    return measure_low_level(FakeEnv(), agent, k=10, distances=distances, n_goals=n_goals, seed=seed, **kwargs)


def test_success_rate_with_scripted_policy():
    df = _measure(DrivesToGoal())
    assert list(df.columns) == ["distance", "success_rate", "mean_final_dist"]
    assert df["distance"].tolist() == [0.5, 1.0, 2.0]
    assert df["success_rate"].tolist() == [1.0, 1.0, 1.0]
    assert df["mean_final_dist"].max() < 1e-6


def test_standing_still_never_succeeds_and_final_distance_equals_goal_distance():
    df = _measure(Standing())
    assert df["success_rate"].tolist() == [0.0, 0.0, 0.0]
    assert df["mean_final_dist"].tolist() == pytest.approx([0.5, 1.0, 2.0])


def test_random_policy_low_success():
    df = _measure(Random(), n_goals=50)
    assert df.loc[df["distance"] == 2.0, "success_rate"].item() < 0.1


def test_success_factor_sets_the_threshold():
    # Stehen bleiben lässt den Rest bei 100 % der Entfernung: erst ab Faktor 1 gilt das als Erfolg.
    assert _measure(Standing(), success_factor=1.0)["success_rate"].tolist() == [1.0, 1.0, 1.0]
    assert _measure(Standing(), success_factor=0.99)["success_rate"].tolist() == [0.0, 0.0, 0.0]


def test_the_policy_is_evaluated_deterministically():
    agent = Standing()
    _measure(agent, distances=(1.0,), n_goals=3)
    assert agent.deterministic_flags and all(agent.deterministic_flags)


def test_same_seed_gives_the_same_table_and_another_seed_other_resets():
    pd.testing.assert_frame_equal(_measure(Random(), seed=1), _measure(Random(), seed=1))
    env1, env2 = FakeEnv(), FakeEnv()
    measure_low_level(env1, Standing(), 10, (1.0,), 5, seed=1)
    measure_low_level(env2, Standing(), 10, (1.0,), 5, seed=2)
    assert env1.reset_seeds != env2.reset_seeds


def test_all_distances_share_the_same_start_layouts():
    env = FakeEnv()
    measure_low_level(env, Standing(), 10, (0.5, 2.0), 4, seed=3)
    assert env.reset_seeds[:4] == env.reset_seeds[4:]


@pytest.mark.parametrize("kwargs", [{"n_goals": 0}, {"distances": ()}, {"distances": (0.0,)}, {"distances": (-1.0,)},
                                    {"success_factor": 0.0}])
def test_bad_arguments_are_rejected(kwargs):
    with pytest.raises(ValueError):
        _measure(Standing(), **kwargs)


def test_a_policy_that_returns_nan_aborts():
    class Broken:
        def act(self, obs, deterministic=False):
            return np.array([math.nan, 0.0])

    with pytest.raises(FloatingPointError):
        _measure(Broken(), distances=(1.0,), n_goals=1)


RULE = {"min_success": {0.5: 0.7, 1.0: 0.5, 2.0: 0.3}}


def _table(rates, distances=(0.5, 1.0, 2.0)):
    return pd.DataFrame({"distance": list(distances), "success_rate": rates, "mean_final_dist": [0.1] * len(distances)})


def test_rule_passes_when_every_distance_reaches_its_minimum():
    result = check_rule(_table([0.9, 0.5, 0.3]), RULE)
    assert result["passed"] and result["reasons"] == []


def test_rule_fails_when_short_goals_not_reached():
    result = check_rule(_table([0.2, 0.9, 0.9]), RULE)
    assert not result["passed"]
    assert len(result["reasons"]) == 1 and "0.5" in result["reasons"][0]


def test_missing_distance_is_reported():
    result = check_rule(_table([0.9, 0.9], distances=(0.5, 1.0)), RULE)
    assert not result["passed"]
    assert any("2.0" in reason and "fehlt" in reason for reason in result["reasons"])


def test_nan_success_rate_fails_the_rule():
    result = check_rule(_table([0.9, math.nan, 0.9]), RULE)
    assert not result["passed"] and any("1.0" in reason for reason in result["reasons"])


def test_rule_without_thresholds_is_an_error():
    with pytest.raises(ValueError):
        check_rule(_table([0.9, 0.9, 0.9]), {})


def test_committed_rule_matches_the_proposal():
    rule = yaml.safe_load((CONFIGS / "hierarchy_rule.yaml").read_text(encoding="utf-8"))
    assert rule["distances"] == [0.5, 1.0, 2.0] and rule["success_factor"] == 0.5 and rule["n_goals"] == 100
    assert rule["min_success"] == {0.5: 0.7, 1.0: 0.5, 2.0: 0.3}
    assert set(rule["min_success"]) == set(rule["distances"])


def _write_run(run_dir: Path) -> None:
    cfg = load_agent_config(CONFIGS / "agent_sac_lag.yaml", {"hidden_sizes": [8, 8]})
    hiro = load_hiro_config(CONFIGS / "hiro.yaml")
    run_dir.mkdir(parents=True)
    (run_dir / "agent_config.json").write_text(json.dumps({**dataclasses.asdict(cfg), "config_hash": "x"}), encoding="utf-8")
    (run_dir / "hiro_config.json").write_text(json.dumps({**dataclasses.asdict(hiro), "config_hash": "y"}), encoding="utf-8")
    torch.save(HiroAgent(cfg, hiro, OBS_DIM, use_budget=True, seed=0).state_dict(), run_dir / "model.pt")


def test_low_level_success_loads_the_saved_low_level_and_reads_k_from_the_run(tmp_path):
    _write_run(tmp_path / "run")
    env = FakeEnv()
    df = low_level_success(tmp_path / "run" / "model.pt", {"episode_len": 100}, [0.5, 2.0], 4, seed=0, env=env)
    assert df["distance"].tolist() == [0.5, 2.0]
    assert df["success_rate"].between(0, 1).all() and np.isfinite(df["mean_final_dist"]).all()
    assert not env.closed  # eine übergebene Umgebung gehört dem Aufrufer


def test_low_level_success_rejects_a_k_that_does_not_divide_the_episode(tmp_path):
    _write_run(tmp_path / "run")
    with pytest.raises(ValueError):
        low_level_success(tmp_path / "run" / "model.pt", {"episode_len": 95}, [1.0], 1, seed=0, env=FakeEnv())


def test_low_level_success_fails_clearly_without_the_run_files(tmp_path):
    (tmp_path / "run").mkdir()
    torch.save({}, tmp_path / "run" / "model.pt")
    with pytest.raises(FileNotFoundError):
        low_level_success(tmp_path / "run" / "model.pt", {"episode_len": 100}, [1.0], 1, seed=0, env=FakeEnv())
