import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "evaluate_k_probe.py"


def _write_runs(root: Path, k: int, returns, costs, reach=0.4, goal_dist=0.2, skip=()):
    for seed, (ret, cost) in enumerate(zip(returns, costs)):
        if seed in skip:
            continue
        run = root / f"hiro_probe_k{k}" / f"hiro_baseline_B25_T1000_s{seed}"
        run.mkdir(parents=True)
        (run / "summary.json").write_text(json.dumps({
            "final_return": ret, "final_cost": cost, "cost_std_last_fifth": 3.0, "multiplier_mean_last_fifth": 0.3,
            "multiplier_std_last_fifth": 0.05, "wall_s": 100.0, "steps_per_s": 30.0 + k, "total_steps": 1000,
            "budget": 25.0}), encoding="utf-8")
        pd.DataFrame({"Lo/ReachRate": [0.0, 0.0, 0.0, 0.0, reach], "Hi/GoalDist": [1.0, 1.0, 1.0, 1.0, goal_dist]}).to_csv(
            run / "progress.csv", index=False)


def _run(tmp_path, ks=("10", "25", "50")):
    out = tmp_path / "result.json"
    process = subprocess.run(
        [sys.executable, str(SCRIPT), "--runs-root", str(tmp_path), "--steps", "1000", "--ks", *ks, "--out", str(out)],
        capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"},
    )
    return process, (json.loads(out.read_text(encoding="utf-8")) if out.exists() else None)


def test_a_complete_probe_picks_k_and_reports_the_hierarchy_columns_and_throughput(tmp_path):
    _write_runs(tmp_path, 10, [4.0, 4.1, 3.9], [20, 22, 24])
    _write_runs(tmp_path, 25, [8.0, 8.1, 7.9], [20, 22, 24], reach=0.6)
    _write_runs(tmp_path, 50, [2.0, 2.1, 1.9], [20, 22, 24])
    process, result = _run(tmp_path)
    assert process.returncode == 0, process.stdout + process.stderr
    assert result["chosen_k"] == 25
    report = result["per_k"]["25"]
    assert (report["steps_per_s"], report["reach_rate_last_fifth"], report["goal_dist_last_fifth"]) == pytest.approx((55.0, 0.6, 0.2))


def test_a_missing_k_is_reported_as_incomplete_and_the_others_still_decide(tmp_path):
    _write_runs(tmp_path, 10, [4.0, 4.1, 3.9], [20, 22, 24])
    _write_runs(tmp_path, 25, [8.0, 8.1, 7.9], [20, 22, 24], skip=(2,))
    process, result = _run(tmp_path, ks=("10", "25"))
    assert process.returncode == 0 and result["chosen_k"] == 10
    assert "unvollständig" in result["per_k"]["25"]["reason"]


def test_without_an_eligible_k_the_exit_code_is_one_but_the_result_is_written(tmp_path):
    _write_runs(tmp_path, 10, [4.0, 4.1, 3.9], [40, 41, 42])
    process, result = _run(tmp_path, ks=("10",))
    assert process.returncode == 1 and result["chosen_k"] is None
