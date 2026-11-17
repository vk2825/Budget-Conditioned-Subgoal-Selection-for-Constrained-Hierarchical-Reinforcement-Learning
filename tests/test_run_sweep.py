import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from chrl.agents.config import load_agent_config
from chrl.launch.commands import command_for_system, sweep_fingerprint
from chrl.launch.matrix import RunSpec, expand_matrix

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"


def _spec(system="sac_flat", budget=25.0, episode_len=1000, seed=3):
    return RunSpec(f"{system}_B{budget:g}_T{episode_len}_s{seed}", system, budget, episode_len, seed)


def _command(spec, **kwargs):
    return command_for_system(spec, Path("runs/x"), 1_000_000, REPO, **kwargs)


def test_command_selects_script_per_system():
    flat, baseline, chrl = (_command(_spec(s)) for s in ("sac_flat", "hiro_baseline", "chrl"))
    assert Path(flat[1]).name == "train_flat.py"
    assert Path(baseline[1]).name == Path(chrl[1]).name == "train_hiro.py"
    assert flat[0] == sys.executable
    for command, seed in ((flat, "3"), (baseline, "3"), (chrl, "3")):
        for option, value in (("--seed", seed), ("--steps", "1000000"), ("--budget", "25.0"),
                              ("--episode-len", "1000"), ("--run-dir", str(Path("runs/x")))):
            assert command[command.index(option) + 1] == value


def test_use_budget_only_for_chrl():
    assert "--use-budget" in _command(_spec("chrl"))
    assert "--use-budget" not in _command(_spec("hiro_baseline"))
    assert "--use-budget" not in _command(_spec("sac_flat"))


def test_unknown_system_raises():
    with pytest.raises(ValueError, match="unbekannt"):
        _command(_spec("ppo_flat"))


def test_extra_arguments_are_passed_through_at_the_end():
    command = _command(_spec(), extra_args=["--set", "lambda_lr=2e-6", "--no-wandb"])
    assert command[-3:] == ["--set", "lambda_lr=2e-6", "--no-wandb"]


def test_fingerprint_changes_with_everything_that_changes_the_result():
    base_cfg = load_agent_config(CONFIGS / "agent_sac_lag.yaml")
    other_cfg = load_agent_config(CONFIGS / "agent_sac_lag.yaml", {"lambda_lr": "5e-7"})
    spec = _spec()
    reference = sweep_fingerprint(spec, 1_000_000, base_cfg)
    assert sweep_fingerprint(spec, 1_000_000, base_cfg) == reference
    assert sweep_fingerprint(spec, 1_000_000, other_cfg) != reference  # anderer Hyperparameter-Wert
    assert sweep_fingerprint(spec, 2_000_000, base_cfg) != reference
    assert sweep_fingerprint(_spec(budget=10.0), 1_000_000, base_cfg) != reference
    assert sweep_fingerprint(_spec(episode_len=500), 1_000_000, base_cfg) != reference


def test_hiro_config_matters_only_for_the_hierarchical_systems():
    cfg = load_agent_config(CONFIGS / "agent_sac_lag.yaml")
    flat, hiro = _spec("sac_flat"), _spec("chrl")
    assert sweep_fingerprint(flat, 1, cfg, {"k": 10}) == sweep_fingerprint(flat, 1, cfg, {"k": 20})
    assert sweep_fingerprint(hiro, 1, cfg, {"k": 10}) != sweep_fingerprint(hiro, 1, cfg, {"k": 20})


def test_validation_matrix_has_ten_flat_runs_with_seeds_zero_to_nine():
    matrix = yaml.safe_load((CONFIGS / "validation_flat.yaml").read_text(encoding="utf-8"))
    runs = expand_matrix(matrix)
    assert [r.run_id for r in runs] == [f"sac_flat_B25_T1000_s{seed}" for seed in range(10)]


def test_dry_run_prints_every_command_without_starting_anything(tmp_path):
    process = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "run_sweep.py"), "--config", str(CONFIGS / "validation_flat.yaml"),
         "--runs-dir", str(tmp_path / "runs"), "--dry-run", "--set", "lambda_lr=2e-6"],
        capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"},
    )
    assert process.returncode == 0, process.stdout + process.stderr
    lines = [line for line in process.stdout.splitlines() if "train_flat.py" in line]
    assert len(lines) == 10 and all("--set lambda_lr=2e-6" in line for line in lines)
    assert not (tmp_path / "runs").exists()  # nichts angelegt, nichts gesperrt


def test_fingerprint_contains_environment_and_code_version():
    cfg = load_agent_config(CONFIGS / "agent_sac_lag.yaml")
    reference = sweep_fingerprint(_spec(), 1, cfg, env_id="SafetyPointGoal1-v0", code_version="abc")
    assert sweep_fingerprint(_spec(), 1, cfg, env_id="SafetyPointGoal2-v0", code_version="abc") != reference
    assert sweep_fingerprint(_spec(), 1, cfg, env_id="SafetyPointGoal1-v0", code_version="abd") != reference


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


def test_code_version_follows_src_and_scripts_only(tmp_path):
    from chrl.launch.commands import code_version

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "scripts").mkdir()
    for args in (("init", "-q"), ("config", "user.email", "a@b.c"), ("config", "user.name", "t")):
        _git(repo, *args)
    (repo / "src" / "a.py").write_text("x = 1\n")
    (repo / "scripts" / "s.py").write_text("y = 1\n")
    (repo / "README.md").write_text("a\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "one")
    first = code_version(repo)
    (repo / "README.md").write_text("b\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "docs")
    assert code_version(repo) == first  # Dokumentation ändert die Version nicht
    (repo / "src" / "a.py").write_text("x = 2\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "code")
    second = code_version(repo)
    assert second != first and not second.endswith("+dirty")
    (repo / "src" / "a.py").write_text("x = 3\n")
    assert code_version(repo) == second + "+dirty"
    plain = tmp_path / "plain"
    plain.mkdir()
    assert code_version(plain) == "unbekannt"


@pytest.mark.parametrize("name", ["sweep.yaml", "validation_flat.yaml"])
def test_matrices_of_the_own_pipeline_only_name_systems_the_launcher_knows(name):
    matrix = yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))
    for run in expand_matrix(matrix):
        command_for_system(run, Path("runs/x"), 1, REPO)  # unbekanntes System -> ValueError


def _dry_run(tmp_path, matrix_text, hiro_text=None, extra_args=()):
    matrix = tmp_path / "matrix.yaml"
    matrix.write_text(matrix_text, encoding="utf-8")
    command = [sys.executable, str(REPO / "scripts" / "run_sweep.py"), "--config", str(matrix),
               "--runs-dir", str(tmp_path / "runs"), "--dry-run"]
    if hiro_text is not None:
        hiro = tmp_path / "hiro.yaml"
        hiro.write_text(hiro_text, encoding="utf-8")
        command += ["--hiro-config", str(hiro)]
    command += list(extra_args)
    return subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "PYTHONUTF8": "1"})


def test_hiro_config_is_passed_only_to_the_hierarchical_runs(tmp_path):
    process = _dry_run(tmp_path, "systems: [sac_flat, chrl]\ncells:\n  - {budget: 25, episode_len: 1000}\nseeds: [0]\n",
                       (CONFIGS / "hiro.yaml").read_text(encoding="utf-8"))
    assert process.returncode == 0, process.stdout + process.stderr
    flat = [line for line in process.stdout.splitlines() if "train_flat.py" in line]
    hier = [line for line in process.stdout.splitlines() if "train_hiro.py" in line]
    assert flat and hier and "--hiro-config" not in flat[0] and "--hiro-config" in hier[0]


def test_a_k_that_does_not_divide_an_episode_length_is_caught_before_any_run_starts(tmp_path):
    process = _dry_run(tmp_path, (CONFIGS / "sweep.yaml").read_text(encoding="utf-8"),
                       "k: 7\ngoal_scale: 2.0\nrelabel_candidates: 6\nrelabel_std: 0.5\n")
    assert process.returncode != 0 and "k=7" in process.stdout + process.stderr


_ONE_CELL = "systems: [sac_flat, hiro_baseline]\ncells:\n  - {budget: 25, episode_len: 1000}\nseeds: [0]\n"


def test_without_base_config_the_commands_and_the_environment_stay_as_before(tmp_path):
    process = _dry_run(tmp_path, _ONE_CELL)
    assert process.returncode == 0, process.stdout + process.stderr
    lines = process.stdout.splitlines()
    assert len(lines) == 2 and all("--config" not in line.split("#")[0] for line in lines)
    assert all("env=SafetyPointGoal1-v0" in line for line in lines)


def test_a_base_config_sets_the_environment_and_goes_to_every_training_command(tmp_path):
    base = tmp_path / "base_other.yaml"
    base.write_text((CONFIGS / "base.yaml").read_text(encoding="utf-8").replace("Goal1", "Goal2"), encoding="utf-8")
    matrix = tmp_path / "matrix.yaml"
    matrix.write_text(_ONE_CELL, encoding="utf-8")
    process = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "run_sweep.py"), "--config", str(matrix), "--runs-dir", str(tmp_path / "runs"),
         "--dry-run", "--base-config", str(base)],
        capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    assert process.returncode == 0, process.stdout + process.stderr
    lines = process.stdout.splitlines()
    assert len(lines) == 2
    for line in lines:
        words = line.split("#")[0].split()
        assert words[words.index("--config") + 1] == str(base)
        assert "env=SafetyPointGoal2-v0" in line


def test_dry_run_of_the_committed_sweep_lists_200_runs_with_both_systems_of_seed_zero_first(tmp_path):
    process = _dry_run(tmp_path, (CONFIGS / "sweep.yaml").read_text(encoding="utf-8"))
    assert process.returncode == 0, process.stdout + process.stderr
    lines = process.stdout.splitlines()
    assert len(lines) == 200
    first_ten = [line.split() for line in lines[:10]]
    assert {words[words.index("--seed") + 1] for words in first_ten} == {"0"}
    assert [("--use-budget" in words) for words in first_ten] == [False, True] * 5  # Baseline vor CHRL in jeder Zelle
    assert {words[words.index("--seed") + 1] for words in (line.split() for line in lines[10:20])} == {"1"}


def test_hiro_set_with_only_flat_systems_is_refused(tmp_path):
    flat_only = "systems: [sac_flat]\ncells:\n  - {budget: 25, episode_len: 1000}\nseeds: [0]\n"
    assert _dry_run(tmp_path, flat_only).returncode == 0  # ohne --hiro-set bleibt alles wie bisher
    process = _dry_run(tmp_path, flat_only, extra_args=["--hiro-set", "reward_mode=gated"])
    assert process.returncode != 0 and "--hiro-set" in process.stdout + process.stderr
    assert not process.stdout.strip()  # kein Lauf wird aufgelistet


def test_hiro_set_with_a_hierarchical_system_still_works(tmp_path):
    process = _dry_run(tmp_path, _ONE_CELL, extra_args=["--hiro-set", "reward_mode=gated"])
    assert process.returncode == 0, process.stdout + process.stderr
    hier = [line for line in process.stdout.splitlines() if "train_hiro.py" in line]
    assert hier and "--hiro-set reward_mode=gated" in hier[0]
