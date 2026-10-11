import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "evaluate_k_probe.py"
RULE = yaml.safe_load((REPO / "configs" / "k_probe_rule.yaml").read_text(encoding="utf-8"))


def _write_runs(root: Path, k: int, returns, costs, reach=0.4, goal_dist=0.2, skip=(), overrides=None):
    for seed, (ret, cost) in enumerate(zip(returns, costs)):
        if seed in skip:
            continue
        run = root / f"hiro_probe_k{k}" / f"hiro_baseline_B25_T1000_s{seed}"
        run.mkdir(parents=True)
        (run / "summary.json").write_text(json.dumps({
            "final_return": ret, "final_cost": cost, "cost_std_last_fifth": 3.0, "multiplier_mean_last_fifth": 0.3,
            "multiplier_std_last_fifth": 0.05, "wall_s": 100.0, "steps_per_s": 30.0 + k, "total_steps": 1000,
            "budget": 25.0, "algo": "hiro_baseline", "use_budget": False, "episode_len": 1000, "k": k,
            "goal_scale": 0.03 * k, **(overrides or {})}), encoding="utf-8")
        pd.DataFrame({"Lo/ReachRate": [0.0, 0.0, 0.0, 0.0, reach], "Hi/GoalDist": [1.0, 1.0, 1.0, 1.0, goal_dist]}).to_csv(
            run / "progress.csv", index=False)


def _run(tmp_path, ks=(10, 25, 50), extra=(), rule=None):
    rule_path = tmp_path / "rule.yaml"
    rule_path.write_text(yaml.safe_dump({**RULE, "steps": 1000, "ks": list(ks), **(rule or {})}), encoding="utf-8")
    out = tmp_path / "result.json"
    process = subprocess.run(
        [sys.executable, str(SCRIPT), "--runs-root", str(tmp_path), "--rule", str(rule_path), "--out", str(out), *extra],
        capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"},
    )
    return process, (json.loads(out.read_text(encoding="utf-8")) if out.exists() else None)


def test_a_complete_probe_picks_k_and_reports_the_hierarchy_columns_and_throughput(tmp_path):
    _write_runs(tmp_path, 10, [4.0, 4.1, 3.9], [20, 22, 24])
    _write_runs(tmp_path, 25, [8.0, 8.1, 7.9], [20, 22, 24], reach=0.6)
    _write_runs(tmp_path, 50, [2.0, 2.1, 1.9], [20, 22, 24])
    process, result = _run(tmp_path)
    assert process.returncode == 0, process.stdout + process.stderr
    assert result["chosen_k"] == 25 and result["final"] is True
    report = result["per_k"]["25"]
    assert (report["steps_per_s"], report["reach_rate_last_fifth"], report["goal_dist_last_fifth"]) == pytest.approx((55.0, 0.6, 0.2))
    assert report["n_reported"] == 3


def test_a_missing_run_gives_a_provisional_result_and_exit_code_two_unless_allowed(tmp_path):
    _write_runs(tmp_path, 10, [4.0, 4.1, 3.9], [20, 22, 24])
    _write_runs(tmp_path, 25, [8.0, 8.1, 7.9], [20, 22, 24], skip=(2,))
    process, result = _run(tmp_path, ks=(10, 25))
    assert process.returncode == 2 and result["final"] is False and result["incomplete"] == [25]
    assert "unvollständig" in result["per_k"]["25"]["reason"] and "VORLÄUFIG" in process.stdout
    allowed, _ = _run(tmp_path, ks=(10, 25), extra=("--allow-incomplete",))
    assert allowed.returncode == 0


def test_without_an_eligible_k_the_exit_code_is_one_but_the_result_is_written(tmp_path):
    _write_runs(tmp_path, 10, [4.0, 4.1, 3.9], [40, 41, 42])
    process, result = _run(tmp_path, ks=(10,))
    assert process.returncode == 1 and result["chosen_k"] is None and result["final"] is True


def test_runs_that_belong_to_another_k_are_not_counted(tmp_path):
    _write_runs(tmp_path, 10, [4.0, 4.1, 3.9], [20, 22, 24])
    _write_runs(tmp_path, 25, [8.0, 8.1, 7.9], [20, 22, 24], overrides={"k": 10, "goal_scale": 0.3})  # falsche Konfiguration im Ordner k25
    process, result = _run(tmp_path, ks=(10, 25))
    assert process.returncode == 2 and result["incomplete"] == [25] and result["chosen_k"] == 10


def test_runs_with_too_few_steps_are_not_counted(tmp_path):
    _write_runs(tmp_path, 10, [4.0, 4.1, 3.9], [20, 22, 24], overrides={"total_steps": 500})
    process, result = _run(tmp_path, ks=(10,))
    assert process.returncode == 2 and result["chosen_k"] is None and result["incomplete"] == [10]


def test_a_corrupt_summary_or_progress_file_does_not_crash_the_evaluation(tmp_path):
    _write_runs(tmp_path, 10, [4.0, 4.1, 3.9], [20, 22, 24])
    _write_runs(tmp_path, 25, [8.0, 8.1, 7.9], [20, 22, 24])
    (tmp_path / "hiro_probe_k25" / "hiro_baseline_B25_T1000_s0" / "summary.json").write_text("{kaputt", encoding="utf-8")
    (tmp_path / "hiro_probe_k10" / "hiro_baseline_B25_T1000_s1" / "progress.csv").write_text("", encoding="utf-8")
    process, result = _run(tmp_path, ks=(10, 25))
    assert process.returncode == 2, process.stdout + process.stderr
    assert result["incomplete"] == [25] and result["chosen_k"] == 10
    assert result["per_k"]["10"]["n_reported"] == 2  # die kaputte progress.csv fehlt im Bericht, nicht in der Wahl


def test_an_old_result_file_does_not_survive_an_aborted_evaluation(tmp_path):
    (tmp_path / "result.json").write_text('{"chosen_k": 25}', encoding="utf-8")
    process = subprocess.run(
        [sys.executable, str(SCRIPT), "--runs-root", str(tmp_path), "--rule", str(tmp_path / "gibt_es_nicht.yaml"),
         "--out", str(tmp_path / "result.json")],
        capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    assert process.returncode == 2 and not (tmp_path / "result.json").exists()
