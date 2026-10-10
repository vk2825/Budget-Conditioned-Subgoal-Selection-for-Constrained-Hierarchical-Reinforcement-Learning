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
