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
from chrl.analysis.hierarchy_checks import (ReferenceController, check_rule, ensure_unique_result_paths,
                                            env_cfg_for_run, evaluate_run, load_low_level, low_level_success,
                                            measure_low_level, reference_table, resolve_distances, result_path)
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


def test_committed_rule_uses_fractions_of_the_goal_scale_and_the_reference_ratio():
    rule = yaml.safe_load((CONFIGS / "hierarchy_rule.yaml").read_text(encoding="utf-8"))
    assert rule == {"distance_fractions": [0.25, 0.5, 1.0, 1.4], "success_factor": 0.5, "n_goals": 100, "min_ratio": 0.5}
    assert max(rule["distance_fractions"]) <= 2 ** 0.5  # nicht über die Ecke des Zielquadrats hinaus


class TurningEnv(FakeEnv):
    """Wie FakeEnv, aber mit Blickrichtung: die Drehaktion dreht um 0.2 rad, die Vorwärtsaktion fährt 0.1 in Blickrichtung."""

    def __init__(self):
        super().__init__()
        self.heading = 0.0

    def reset(self, seed=None):
        self.heading = 0.0
        return super().reset(seed)

    def step(self, action):
        self.t += 1
        self.heading += 0.2 * float(action[1])
        self.pos = self.pos + 0.1 * float(action[0]) * np.array([np.cos(self.heading), np.sin(self.heading)])
        info = {"pose": (float(self.pos[0]), float(self.pos[1]), self.heading), "budget_remaining": self.remaining}
        return np.zeros(OBS_DIM), 0.0, 0.0, False, False, info


def _goal_obs(gx, gy):
    return np.concatenate([np.zeros(OBS_DIM), [gx, gy]])


def test_reference_controller_drives_forward_to_a_goal_ahead_and_turns_towards_a_goal_on_the_side():
    controller = ReferenceController()
    ahead, left, right, behind = (controller.act(_goal_obs(*g)) for g in ((1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (-1.0, 0.0)))
    assert ahead[0] > 0 and ahead[1] == 0
    assert left[1] > 0 > right[1]
    assert behind[0] == 0 and abs(behind[1]) == 1.0  # hinter dem Roboter: erst drehen, nicht fahren
    for action in (ahead, left, right, behind):
        assert np.all(np.abs(action) <= 1.0)


def test_reference_controller_stands_still_at_the_goal():
    assert np.allclose(ReferenceController().act(_goal_obs(0.0, 0.0)), 0.0)


def test_reference_controller_reaches_goals_in_a_world_where_turning_works():
    df = reference_table(TurningEnv(), k=40, distances=[0.3, 0.6], n_goals=20, seed=0)
    assert (df["success_rate"] >= 0.8).all()


def test_reference_controller_ignores_the_deterministic_flag():
    controller = ReferenceController()
    assert np.array_equal(controller.act(_goal_obs(1.0, 0.5), True), controller.act(_goal_obs(1.0, 0.5), False))


def test_distances_are_resolved_from_fractions_of_the_goal_scale_or_given_directly():
    assert resolve_distances({"distance_fractions": [0.5, 1.0]}, goal_scale=0.8) == pytest.approx([0.4, 0.8])
    assert resolve_distances({"distances": [0.5, 1.0]}, goal_scale=0.8) == [0.5, 1.0]
    with pytest.raises(ValueError):
        resolve_distances({}, goal_scale=0.8)
    with pytest.raises(ValueError):
        resolve_distances({"distances": [1.0], "distance_fractions": [1.0]}, goal_scale=0.8)


RATIO_RULE = {"min_ratio": 0.5}


def _reference(rates, distances=(0.5, 1.0, 2.0)):
    return _table(rates, distances)


def test_ratio_rule_passes_when_the_low_level_reaches_enough_of_what_the_reference_reaches():
    result = check_rule(_table([0.5, 0.4, 0.1]), RATIO_RULE, reference=_reference([0.9, 0.8, 0.2]))
    assert result["passed"] and result["reasons"] == []


def test_ratio_rule_fails_below_the_share_of_the_reference():
    result = check_rule(_table([0.3, 0.4, 0.1]), RATIO_RULE, reference=_reference([0.9, 0.8, 0.2]))
    assert not result["passed"] and len(result["reasons"]) == 1 and "0.5" in result["reasons"][0]


def test_ratio_rule_with_a_reference_that_reaches_nothing_gives_no_verdict_instead_of_a_pass():
    result = check_rule(_table([0.0, 0.0, 0.0]), RATIO_RULE, reference=_reference([0.0, 0.0, 0.0]))
    assert result["passed"] is None and any("nicht aussagekräftig" in reason for reason in result["reasons"])


def test_ratio_rule_demands_nothing_where_the_reference_reaches_nothing_but_still_judges_the_rest():
    ok = check_rule(_table([0.0, 0.5, 0.0]), RATIO_RULE, reference=_reference([0.0, 0.8, 0.0]))
    bad = check_rule(_table([0.0, 0.1, 0.0]), RATIO_RULE, reference=_reference([0.0, 0.8, 0.0]))
    assert ok["passed"] is True and bad["passed"] is False


def test_a_reference_that_covers_other_distances_is_an_error():
    with pytest.raises(ValueError):
        check_rule(_table([0.5, 0.5, 0.5]), RATIO_RULE, reference=_reference([0.9, 0.9], distances=(0.5, 1.0)))
    with pytest.raises(ValueError):
        check_rule(_table([0.5, 0.5, 0.5]), RATIO_RULE, reference=_reference([0.9, 0.9, 0.9], distances=(0.5, 1.0, 3.0)))


def test_a_reference_with_nan_is_an_error_and_not_a_pass():
    with pytest.raises(ValueError):
        check_rule(_table([0.5, 0.5, 0.5]), RATIO_RULE, reference=_reference([0.9, math.nan, 0.9]))


@pytest.mark.parametrize("ratio", [0.0, -0.5])
def test_a_ratio_that_demands_nothing_is_an_error(ratio):
    with pytest.raises(ValueError):
        check_rule(_table([0.5, 0.5, 0.5]), {"min_ratio": ratio}, reference=_reference([0.9, 0.9, 0.9]))


def test_a_rate_that_equals_the_threshold_up_to_rounding_passes():
    result = check_rule(_table([0.7 * 0.58], distances=(0.5,)), {"min_ratio": 0.7}, reference=_reference([0.58], distances=(0.5,)))
    assert result["passed"] is True
    assert check_rule(_table([0.2], distances=(0.5,)), {"min_success": {0.5: 0.2 + 1e-12}})["passed"] is True
    assert check_rule(_table([0.2], distances=(0.5,)), {"min_success": {0.5: 0.2 + 1e-6}})["passed"] is False


def test_ratio_rule_needs_a_reference():
    with pytest.raises(ValueError):
        check_rule(_table([0.9, 0.9, 0.9]), RATIO_RULE)


def test_both_kinds_of_threshold_can_be_combined():
    result = check_rule(_table([0.5, 0.4, 0.1]), {**RULE, **RATIO_RULE}, reference=_reference([0.9, 0.8, 0.2]))
    assert not result["passed"]  # absolute Mindestquote 0.7 bei 0.5 nicht erreicht


def _write_run(run_dir: Path, summary=True) -> None:
    cfg = load_agent_config(CONFIGS / "agent_sac_lag.yaml", {"hidden_sizes": [8, 8]})
    hiro = load_hiro_config(CONFIGS / "hiro.yaml")
    run_dir.mkdir(parents=True)
    (run_dir / "agent_config.json").write_text(json.dumps({**dataclasses.asdict(cfg), "config_hash": "x"}), encoding="utf-8")
    (run_dir / "hiro_config.json").write_text(json.dumps({**dataclasses.asdict(hiro), "config_hash": "y"}), encoding="utf-8")
    torch.save(HiroAgent(cfg, hiro, OBS_DIM, use_budget=True, seed=0).state_dict(), run_dir / "model.pt")
    if summary:
        (run_dir / "summary.json").write_text(json.dumps(
            {"episode_len": 100, "budget": 25.0, "env_id": "SafetyPointGoal1-v0", "k": hiro.k}), encoding="utf-8")


def test_load_low_level_takes_the_low_weights_and_not_the_high_ones(tmp_path):
    _write_run(tmp_path / "run")
    saved = torch.load(tmp_path / "run" / "model.pt", weights_only=False)
    low = load_low_level(tmp_path / "run" / "model.pt", obs_dim=OBS_DIM)
    for name, tensor in saved["low"]["actor"].items():
        assert torch.equal(low.actor.state_dict()[name], tensor)
    first = next(iter(saved["low"]["actor"]))
    assert low.actor.state_dict()[first].shape != saved["high"]["actor"][first].shape or not torch.equal(
        low.actor.state_dict()[first], saved["high"]["actor"][first])


def test_low_level_success_loads_the_saved_low_level_and_reads_k_from_the_run(tmp_path):
    _write_run(tmp_path / "run")
    env = FakeEnv()
    df = low_level_success(tmp_path / "run" / "model.pt", {"episode_len": 100}, [0.5, 2.0], 4, seed=0, env=env)
    assert df["distance"].tolist() == [0.5, 2.0]
    assert df["success_rate"].between(0, 1).all() and np.isfinite(df["mean_final_dist"]).all()
    assert not env.closed  # eine übergebene Umgebung gehört dem Aufrufer


def test_env_settings_come_from_the_run_and_a_deviating_request_is_an_error(tmp_path):
    _write_run(tmp_path / "run")
    assert env_cfg_for_run(tmp_path / "run") == {"env_id": "SafetyPointGoal1-v0", "episode_len": 100, "budget": 25.0}
    assert env_cfg_for_run(tmp_path / "run", episode_len=100, budget=25.0)["episode_len"] == 100
    with pytest.raises(ValueError):
        env_cfg_for_run(tmp_path / "run", episode_len=1000)
    with pytest.raises(ValueError):
        env_cfg_for_run(tmp_path / "run", budget=10.0)


def test_env_settings_need_the_summary_of_a_finished_run(tmp_path):
    _write_run(tmp_path / "run", summary=False)
    with pytest.raises(FileNotFoundError):
        env_cfg_for_run(tmp_path / "run")


def test_result_files_of_runs_with_the_same_name_in_different_folders_do_not_collide(tmp_path):
    a, b = tmp_path / "hiro_probe_k10" / "hiro_baseline_B25_T1000_s0", tmp_path / "hiro_probe_k25" / "hiro_baseline_B25_T1000_s0"
    assert result_path(tmp_path, a) != result_path(tmp_path, b)
    assert result_path(tmp_path, a).name == "hierarchy_hiro_probe_k10_hiro_baseline_B25_T1000_s0.json"
    ensure_unique_result_paths([a, b], tmp_path)
    with pytest.raises(ValueError):
        ensure_unique_result_paths([a, a], tmp_path)


def test_low_level_success_rejects_a_k_that_does_not_divide_the_episode(tmp_path):
    _write_run(tmp_path / "run")
    with pytest.raises(ValueError):
        low_level_success(tmp_path / "run" / "model.pt", {"episode_len": 95}, [1.0], 1, seed=0, env=FakeEnv())


PROBE_RULE = {"distance_fractions": [0.5, 1.0], "success_factor": 0.5, "n_goals": 3, "min_ratio": 0.5}


def test_evaluate_run_reports_both_tables_with_distances_from_the_goal_scale_of_the_run(tmp_path):
    _write_run(tmp_path / "run")
    scale = load_hiro_config(CONFIGS / "hiro.yaml").goal_scale
    env = FakeEnv()
    result = evaluate_run(tmp_path / "run", {"episode_len": 100}, PROBE_RULE, seed=0, env=env)
    assert result["distances"] == pytest.approx([0.5 * scale, scale])
    assert result["goal_scale"] == scale and result["k"] == load_hiro_config(CONFIGS / "hiro.yaml").k
    assert [row["distance"] for row in result["table"]] == pytest.approx(result["distances"])
    assert [row["distance"] for row in result["reference"]] == pytest.approx(result["distances"])
    assert result["passed"] in (True, False, None) and isinstance(result["reasons"], list)
    assert result["passed"] is not False or result["reasons"]  # ein Durchfall nennt immer einen Grund
    assert result["run_dir"] == str(tmp_path / "run")
    assert not env.closed


def test_evaluate_run_only_measures_the_reference_when_the_rule_or_the_caller_asks_for_it(tmp_path):
    _write_run(tmp_path / "run")
    absolute = {"distances": [0.5], "success_factor": 0.5, "n_goals": 2, "min_success": {0.5: 0.0}}
    result = evaluate_run(tmp_path / "run", {"episode_len": 100}, absolute, seed=0, env=FakeEnv())
    assert result["reference"] is None and result["passed"] is True
    with_reference = evaluate_run(tmp_path / "run", {"episode_len": 100}, absolute, seed=0, env=FakeEnv(),
                                  with_reference=True)
    assert len(with_reference["reference"]) == 1


def test_evaluate_run_fails_with_a_reason_when_the_minimum_cannot_be_met(tmp_path):
    _write_run(tmp_path / "run")
    impossible = {"distances": [0.5], "success_factor": 0.5, "n_goals": 2, "min_success": {0.5: 1.01}}
    result = evaluate_run(tmp_path / "run", {"episode_len": 100}, impossible, seed=0, env=FakeEnv())
    assert result["passed"] is False and result["reasons"]


def test_evaluate_run_without_thresholds_is_an_error_unless_a_report_is_requested(tmp_path):
    _write_run(tmp_path / "run")
    rule = {"distance_fractions": [1.0], "success_factor": 0.5, "n_goals": 2}
    with pytest.raises(ValueError):
        evaluate_run(tmp_path / "run", {"episode_len": 100}, rule, seed=0, env=FakeEnv())
    result = evaluate_run(tmp_path / "run", {"episode_len": 100}, rule, seed=0, env=FakeEnv(), report_only=True)
    assert result["passed"] is None and result["reasons"] == [] and result["reference"] is not None


@pytest.mark.parametrize("rule", [
    {"distance_fractions": [1.0], "success_factor": 0.5, "n_goals": 2, "min_ration": 0.5},  # Tippfehler
    {"distance_fractions": [1.0], "n_goals": 2, "min_ratio": 0.5},  # success_factor fehlt
    {"distance_fractions": [1.0], "success_factor": 0.5, "min_ratio": 0.5},  # n_goals fehlt
    {"distance_fractions": [1.0], "success_factor": 0.5, "n_goals": 2.5, "min_ratio": 0.5},
    {"distance_fractions": [1.0], "success_factor": 0.5, "n_goals": 2, "min_success": {}},  # leer: keine Schwelle
])
def test_evaluate_run_rejects_rules_with_typos_missing_or_empty_entries(tmp_path, rule):
    _write_run(tmp_path / "run")
    with pytest.raises(ValueError):
        evaluate_run(tmp_path / "run", {"episode_len": 100}, rule, seed=0, env=FakeEnv())


def test_evaluate_run_needs_the_summary_of_a_finished_run(tmp_path):
    _write_run(tmp_path / "run", summary=False)
    with pytest.raises(FileNotFoundError):
        evaluate_run(tmp_path / "run", {"episode_len": 100}, PROBE_RULE, seed=0, env=FakeEnv())


def test_low_level_success_fails_clearly_without_the_run_files(tmp_path):
    (tmp_path / "run").mkdir()
    torch.save({}, tmp_path / "run" / "model.pt")
    with pytest.raises(FileNotFoundError):
        low_level_success(tmp_path / "run" / "model.pt", {"episode_len": 100}, [1.0], 1, seed=0, env=FakeEnv())
