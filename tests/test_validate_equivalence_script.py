import json
import os
import subprocess
import sys
from pathlib import Path

from chrl.analysis.validation import expected_config_hash

REPO = Path(__file__).resolve().parents[1]
AGENT_CONFIG = REPO / "configs" / "agent_sac_lag.yaml"
SCRIPT = REPO / "scripts" / "validate_equivalence.py"
COSTS = [20.0, 22.0, 18.0, 24.0, 21.0, 23.0]


def _write_runs(root: Path, system: str, costs, seeds, config_hash=None):
    for seed in seeds:
        run = root / f"{system}_B25_T1000_s{seed}"
        run.mkdir(parents=True)
        if system == "sac_flat":
            (run / "agent_config.json").write_text(json.dumps({"config_hash": config_hash}), encoding="utf-8")
        (run / "summary.json").write_text(json.dumps({
            "final_return": 10.0 + seed, "final_cost": costs[seed], "cost_std_last_fifth": 3.0,
            "multiplier_mean_last_fifth": 0.3, "multiplier_std_last_fifth": 0.05, "wall_s": 100.0, "total_steps": 1000,
            "budget": 25.0}), encoding="utf-8")


def _run(tmp_path, own_costs, own_split=((0, 1, 2), (3, 4, 5)), ref_split=((0, 1, 2), (3, 4, 5)), config_hash=None):
    good = config_hash or expected_config_hash(AGENT_CONFIG)
    for index, seeds in enumerate(own_split):
        _write_runs(tmp_path / f"own{index}", "sac_flat", own_costs, seeds, good)
    for index, seeds in enumerate(ref_split):
        _write_runs(tmp_path / f"ref{index}", "SACLag", COSTS, seeds)
    out = tmp_path / "result.json"
    process = subprocess.run(
        [sys.executable, str(SCRIPT), "--own-dir", *[str(tmp_path / f"own{i}") for i in range(len(own_split))],
         "--ref-dir", *[str(tmp_path / f"ref{i}") for i in range(len(ref_split))],
         "--steps", "1000", "--own-seeds", "6", "--ref-seeds", "6", "--out", str(out)],
        capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"},
    )
    return process, (json.loads(out.read_text(encoding="utf-8")) if out.exists() else None)


def test_equal_groups_from_two_folders_each_are_equivalent_and_exit_zero(tmp_path):
    process, result = _run(tmp_path, [c + 0.5 for c in COSTS])
    assert process.returncode == 0, process.stdout + process.stderr
    assert result["outcome"] == "äquivalent" and result["n_own"] == 6 and result["n_ref"] == 6
    assert result["own_final_cost"] == [c + 0.5 for c in COSTS]  # nach Seed sortiert, über beide Ordner
    assert "Urteil: äquivalent" in process.stdout


def test_a_clear_shift_gives_another_verdict_exit_one_and_still_writes_the_result(tmp_path):
    process, result = _run(tmp_path, [c + 30.0 for c in COSTS])
    assert process.returncode == 1 and result["outcome"] == "verschieden" and result["equivalent"] is False


def test_missing_duplicate_or_wrong_seeds_make_a_comparison_impossible(tmp_path):
    process, result = _run(tmp_path / "missing", COSTS, own_split=((0, 1, 2), (3, 4)))
    assert process.returncode == 2 and result is None and "gefundene Seeds" in process.stderr
    process, result = _run(tmp_path / "duplicate", COSTS, own_split=((0, 1, 2), (2, 3, 4, 5)))
    assert process.returncode == 2 and result is None


def test_runs_made_with_other_hyperparameters_do_not_count(tmp_path):
    process, result = _run(tmp_path, COSTS, config_hash="nicht-die-festgelegte-konfiguration")
    assert process.returncode == 2 and result is None and "mismatch" in process.stderr
