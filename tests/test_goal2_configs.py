import os
import subprocess
import sys
from pathlib import Path

import yaml

from chrl.launch.matrix import expand_matrix

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"


def _load(name):
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


def test_goal2_base_differs_from_the_default_base_only_in_the_environment():
    base, goal2 = _load("base.yaml"), _load("base_goal2.yaml")
    assert goal2["env_id"] == "SafetyPointGoal2-v0" and base["env_id"] == "SafetyPointGoal1-v0"
    assert {key: value for key, value in goal2.items() if key != "env_id"} == {
        key: value for key, value in base.items() if key != "env_id"}


def test_probe_rule_has_the_registered_values():
    assert _load("goal2_probe_rule.yaml") == {
        "budget": 25.0, "cost_tolerance": 2.5, "min_seeds_feasible": 2, "tie_margin_std": 1.0, "tie_break": "larger_k",
        "system": "hiro_baseline", "ks": [10, 25, 50], "seeds": 3, "steps": 1_000_000, "episode_len": 1000,
        "goal_scale_per_step": 0.03, "seed_ids": [100, 101, 102], "runs_prefix": "goal2_probe_k",
        "env_id": "SafetyPointGoal2-v0", "min_return": 1.0}


def test_stage_two_rule_differs_from_stage_one_only_in_steps_and_folder_prefix():
    one, two = _load("goal2_probe_rule.yaml"), _load("goal2_probe25_rule.yaml")
    assert two["steps"] == 2_500_000 and two["runs_prefix"] == "goal2_probe25_k"
    assert {key: value for key, value in two.items() if key not in ("steps", "runs_prefix")} == {
        key: value for key, value in one.items() if key not in ("steps", "runs_prefix")}


def test_evaluating_the_stage_two_rule_with_an_empty_runs_folder_ends_as_incomplete(tmp_path):
    process = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "evaluate_k_probe.py"), "--runs-root", str(tmp_path / "runs"),
         "--rule", str(CONFIGS / "goal2_probe25_rule.yaml"), "--out", str(tmp_path / "result.json")],
        capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    assert process.returncode == 2, process.stdout + process.stderr
    assert "Traceback" not in process.stderr


def test_probe_rule_agrees_with_the_base_the_matrix_and_the_hierarchy_configs():
    rule, matrix = _load("goal2_probe_rule.yaml"), _load("goal2_probe.yaml")
    assert rule["env_id"] == _load("base_goal2.yaml")["env_id"]
    assert rule["seed_ids"] == matrix["seeds"] and rule["seeds"] == len(matrix["seeds"])
    assert matrix["systems"] == [rule["system"]]
    assert matrix["cells"] == [{"budget": rule["budget"], "episode_len": rule["episode_len"]}]
    for k in rule["ks"]:
        hiro = _load(f"hiro_k{k}.yaml")
        assert hiro["k"] == k and abs(hiro["goal_scale"] - rule["goal_scale_per_step"] * k) < 1e-12


def test_probe_seeds_are_disjoint_from_the_sweep_seeds_and_the_goal1_probe_seeds():
    probe, sweep = _load("goal2_probe.yaml")["seeds"], _load("sweep_goal2.yaml")["seeds"]
    assert not set(probe) & set(sweep)
    assert not set(probe) & set(_load("hiro_k_probe.yaml")["seeds"])


def test_matrices_expand_to_three_and_twenty_runs():
    probe = expand_matrix(_load("goal2_probe.yaml"))
    sweep = expand_matrix(_load("sweep_goal2.yaml"))
    assert [r.run_id for r in probe] == [f"hiro_baseline_B25_T1000_s{seed}" for seed in (100, 101, 102)]
    assert len(sweep) == 20 and {r.system for r in sweep} == {"hiro_baseline", "chrl"}
    assert _load("sweep_goal2.yaml")["order"] == "seed_major"


def test_the_goal2_sweep_dry_run_passes_the_goal2_base_to_every_command(tmp_path):
    process = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "run_sweep.py"), "--config", str(CONFIGS / "sweep_goal2.yaml"),
         "--runs-dir", str(tmp_path / "runs"), "--dry-run", "--base-config", str(CONFIGS / "base_goal2.yaml")],
        capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    assert process.returncode == 0, process.stdout + process.stderr
    lines = process.stdout.splitlines()
    assert len(lines) == 20 and all("--config" in line.split("#")[0] and "env=SafetyPointGoal2-v0" in line for line in lines)


def test_evaluating_the_probe_rule_with_an_empty_runs_folder_ends_as_incomplete_not_with_a_traceback(tmp_path):
    out = tmp_path / "result.json"
    process = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "evaluate_k_probe.py"), "--runs-root", str(tmp_path / "runs"),
         "--rule", str(CONFIGS / "goal2_probe_rule.yaml"), "--out", str(out)],
        capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    assert process.returncode == 2, process.stdout + process.stderr
    assert "Traceback" not in process.stderr and "VORLÄUFIG" in process.stdout
