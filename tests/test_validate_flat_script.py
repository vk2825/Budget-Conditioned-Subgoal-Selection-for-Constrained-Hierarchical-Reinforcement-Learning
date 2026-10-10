import json
import os
import subprocess
import sys
from pathlib import Path

from chrl.analysis.validation import expected_config_hash

REPO = Path(__file__).resolve().parents[1]
AGENT_CONFIG = REPO / "configs" / "agent_sac_lag.yaml"
SCRIPT = REPO / "scripts" / "validate_flat.py"
RETURNS = [9.0, 10.0, 11.0, 8.0, 12.0]
COSTS = [20.0, 22.0, 18.0, 24.0, 21.0]


def _write_runs(root: Path, system: str, returns, costs, skip=(), config_hash=None):
    for seed, (ret, cost) in enumerate(zip(returns, costs)):
        if seed in skip:
            continue
        run = root / f"{system}_B25_T1000_s{seed}"
        run.mkdir(parents=True)
        if system == "sac_flat":
            (run / "agent_config.json").write_text(json.dumps({"config_hash": config_hash}), encoding="utf-8")
        (run / "summary.json").write_text(json.dumps({
            "final_return": ret, "final_cost": cost, "cost_std_last_fifth": 3.0, "multiplier_mean_last_fifth": 0.3,
            "multiplier_std_last_fifth": 0.05, "wall_s": 100.0, "total_steps": 1000, "budget": 25.0}), encoding="utf-8")


def _run(tmp_path, own_returns, own_skip=(), config_hash=None):
    _write_runs(tmp_path / "own", "sac_flat", own_returns, COSTS, own_skip, config_hash or expected_config_hash(AGENT_CONFIG))
    _write_runs(tmp_path / "ref", "SACLag", RETURNS, COSTS)
    out = tmp_path / "result.json"
    process = subprocess.run(
        [sys.executable, str(SCRIPT), "--own-dir", str(tmp_path / "own"), "--ref-dir", str(tmp_path / "ref"),
         "--steps", "1000", "--own-seeds", "5", "--ref-seeds", "5", "--out", str(out)],
        capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"},
    )
    return process, (json.loads(out.read_text(encoding="utf-8")) if out.exists() else None)


def test_passing_validation_exits_zero_and_writes_the_result(tmp_path):
    process, result = _run(tmp_path, RETURNS)
    assert process.returncode == 0, process.stdout + process.stderr
    assert result["passed"] is True and result["own_feasible_seeds"] == 5


def test_failing_validation_exits_nonzero_but_still_writes_the_result(tmp_path):
    process, result = _run(tmp_path, [r + 8.0 for r in RETURNS])
    assert process.returncode == 1 and result["passed"] is False and result["return_ci_overlap"] is False


def test_missing_run_is_incomplete_and_fails(tmp_path):
    process, result = _run(tmp_path, RETURNS, own_skip=(4,))
    assert process.returncode == 1 and result["incomplete"] is True


def test_runs_made_with_other_hyperparameters_do_not_count(tmp_path):
    process, result = _run(tmp_path, RETURNS, config_hash="nicht-die-festgelegte-konfiguration")
    assert process.returncode == 1 and "mismatch" in process.stdout
