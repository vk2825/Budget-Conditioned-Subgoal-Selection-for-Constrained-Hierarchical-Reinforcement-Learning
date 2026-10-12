import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from chrl.analysis.budget_floor import decide, load_variant, run_metrics

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "compare_budget_floor.py"
RULE = {"epochs": 25, "first_epoch": 15, "last_epoch": 24, "sd_factor": 1.0, "floor": -1.0}


def _write_run(root: Path, name: str, ret: float, cost: float, nan_at=None, epochs=25, summary=True):
    run = root / name
    run.mkdir(parents=True)
    frame = pd.DataFrame({
        "Train/Epoch": np.arange(epochs), "Metrics/EpRet": np.full(epochs, ret), "Metrics/EpCost": np.full(epochs, cost),
        "Hi/CostCriticLoss": np.linspace(0.1, 0.5, epochs), "Hi/Loss_reward_critic": np.linspace(0.2, 0.6, epochs),
    })
    if nan_at is not None:
        frame.loc[nan_at, "Metrics/EpRet"] = np.nan
    frame.to_csv(run / "progress.csv", index=False)
    if summary:
        (run / "summary.json").write_text(json.dumps({"total_steps": epochs * 20000}), encoding="utf-8")
    return run


def _group(root: Path, rets, costs, **kwargs):
    for seed, (ret, cost) in enumerate(zip(rets, costs)):
        _write_run(root, f"chrl_B10_T1000_s{seed}", ret, cost, **kwargs)
    return root


def test_run_metrics_average_the_chosen_epochs_and_take_the_critic_maxima(tmp_path):
    run = _write_run(tmp_path, "r", 5.0, 30.0)
    frame = pd.read_csv(run / "progress.csv")
    frame.loc[15:24, "Metrics/EpRet"] = np.arange(10, dtype=float)  # Mittel 4,5
    frame.loc[3, "Hi/CostCriticLoss"] = 9.0
    frame.to_csv(run / "progress.csv", index=False)
    metrics = run_metrics(run, RULE)
    assert metrics["failed"] is False and metrics["ret"] == pytest.approx(4.5) and metrics["cost"] == pytest.approx(30.0)
    assert metrics["max_cost_critic_loss"] == 9.0 and metrics["max_reward_critic_loss"] == pytest.approx(0.6)


@pytest.mark.parametrize("kwargs, reason", [({"nan_at": 7}, "nicht endlich"), ({"epochs": 20}, "Epochen"),
                                            ({"summary": False}, "summary.json")])
def test_a_run_is_failed_for_nan_missing_epochs_or_missing_summary(tmp_path, kwargs, reason):
    metrics = run_metrics(_write_run(tmp_path, "r", 5.0, 30.0, **kwargs), RULE)
    assert metrics["failed"] is True and reason in metrics["reason"]


def _runs(rets, costs, failed=()):
    return [{"failed": i in failed, "ret": r, "cost": c} for i, (r, c) in enumerate(zip(rets, costs))]


def test_rule_a_unclipped_failure_without_clipped_failure_chooses_the_floor():
    result = decide(_runs([5, 5, 5], [30, 30, 30], failed=(1,)), _runs([5, 5, 5], [30, 30, 30]), RULE)
    assert (result["decision"], result["rule"]) == ("floor", "a")


def test_rule_b_clipped_failure_without_unclipped_failure_chooses_no_floor():
    result = decide(_runs([5, 5, 5], [30, 30, 30]), _runs([5, 5, 5], [30, 30, 30], failed=(0,)), RULE)
    assert (result["decision"], result["rule"]) == ("free", "b")


def test_failures_in_both_variants_give_no_information_and_fall_back_to_the_floor():
    result = decide(_runs([5, 5], [30, 30], failed=(0,)), _runs([5, 5], [30, 30], failed=(1,)), RULE)
    assert (result["decision"], result["rule"]) == ("floor", "d") and "beide" in result["note"]


def test_rule_c_clearly_worse_with_floor_chooses_no_floor():
    free = _runs([10.0, 11.0, 12.0], [25.0, 26.0, 27.0])  # sd 1 in beiden Größen
    worse_return = _runs([7.0, 8.0, 9.0], [25.0, 26.0, 27.0])  # Return 3 niedriger (> 1 sd)
    assert decide(free, worse_return, RULE)["decision"] == "free"
    worse_cost = _runs([10.0, 11.0, 12.0], [28.5, 29.5, 30.5])  # Kosten 3,5 höher
    result = decide(free, worse_cost, RULE)
    assert (result["decision"], result["rule"]) == ("free", "c")


def test_rule_c_clearly_better_with_floor_chooses_the_floor():
    free = _runs([10.0, 11.0, 12.0], [25.0, 26.0, 27.0])
    better = _runs([13.5, 14.5, 15.5], [25.0, 26.0, 27.0])
    result = decide(free, better, RULE)
    assert (result["decision"], result["rule"]) == ("floor", "c")


def test_rule_d_no_measurable_difference_or_a_mixed_picture_chooses_the_floor():
    free = _runs([10.0, 11.0, 12.0], [25.0, 26.0, 27.0])
    same = _runs([10.2, 11.2, 12.2], [25.2, 26.2, 27.2])
    assert (decide(free, same, RULE)["decision"], decide(free, same, RULE)["rule"]) == ("floor", "d")
    mixed = _runs([14.0, 15.0, 16.0], [29.0, 30.0, 31.0])  # Return besser UND Kosten höher
    assert (decide(free, mixed, RULE)["decision"], decide(free, mixed, RULE)["rule"]) == ("floor", "d")


def test_the_difference_must_exceed_the_larger_seed_sd_of_the_two_groups():
    free = _runs([10.0, 12.0, 14.0], [26.0, 26.0, 26.0])  # sd Return 2
    floor_lower = _runs([7.0, 7.1, 7.2], [26.0, 26.0, 26.0])  # eigene sd klein, Abstand 5 > 2
    assert decide(free, floor_lower, RULE)["decision"] == "free"
    inside = _runs([10.5, 10.6, 10.7], [26.0, 26.0, 26.0])  # Abstand 1,5 < 2
    assert decide(free, inside, RULE)["decision"] == "floor"


def test_a_group_needs_at_least_two_runs():
    with pytest.raises(ValueError, match="mindestens 2"):
        decide(_runs([5.0], [30.0]), _runs([5.0, 6.0], [30.0, 31.0]), RULE)


def test_load_variant_needs_the_expected_number_of_runs(tmp_path):
    _group(tmp_path, [5.0, 6.0], [30.0, 31.0])
    assert len(load_variant(tmp_path, RULE, expected_runs=2)) == 2
    with pytest.raises(ValueError, match="erwartet 3"):
        load_variant(tmp_path, RULE, expected_runs=3)


def _run_script(tmp_path, free, floor):
    rule = tmp_path / "rule.yaml"
    rule.write_text(yaml.safe_dump({**RULE, "expected_runs": 3}), encoding="utf-8")
    out = tmp_path / "out.json"
    process = subprocess.run(
        [sys.executable, str(SCRIPT), "--free-dir", str(free), "--floor-dir", str(floor), "--rule", str(rule), "--out", str(out)],
        capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    return process, (json.loads(out.read_text(encoding="utf-8")) if out.exists() else None)


def test_script_writes_the_decision_and_exits_zero(tmp_path):
    free = _group(tmp_path / "free", [10.0, 11.0, 12.0], [25.0, 26.0, 27.0])
    floor = _group(tmp_path / "floor", [7.0, 8.0, 9.0], [25.0, 26.0, 27.0])
    process, result = _run_script(tmp_path, free, floor)
    assert process.returncode == 0, process.stdout + process.stderr
    assert result["decision"] == "free" and result["rule"] == "c" and "Entscheidung" in process.stdout


def test_script_aborts_with_two_when_runs_are_missing(tmp_path):
    free = _group(tmp_path / "free", [10.0, 11.0, 12.0], [25.0, 26.0, 27.0])
    floor = _group(tmp_path / "floor", [7.0, 8.0], [25.0, 26.0])
    process, result = _run_script(tmp_path, free, floor)
    assert process.returncode == 2 and result is None
