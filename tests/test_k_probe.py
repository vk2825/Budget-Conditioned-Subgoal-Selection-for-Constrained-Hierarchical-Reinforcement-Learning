import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from chrl.analysis.k_probe import choose_k, expected_summary, rule_seed_ids, runs_dir_name, verify_runs

RULE = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "k_probe_rule.yaml").read_text(encoding="utf-8"))


def _runs(returns, costs, statuses=None):
    statuses = statuses or ["ok"] * len(returns)
    return pd.DataFrame({
        "run_id": [f"hiro_baseline_B25_T1000_s{i}" for i in range(len(returns))],
        "status": statuses,
        "final_return": [r if s == "ok" else np.nan for r, s in zip(returns, statuses)],
        "final_cost": [c if s == "ok" else np.nan for c, s in zip(costs, statuses)],
    })


FEASIBLE = [20.0, 22.0, 24.0]


def test_committed_rule_has_the_registered_values():
    assert RULE == {"budget": 25.0, "cost_tolerance": 2.5, "min_seeds_feasible": 2, "tie_margin_std": 1.0,
                    "tie_break": "larger_k", "system": "hiro_baseline", "ks": [10, 25, 50], "seeds": 3,
                    "steps": 1_000_000, "episode_len": 1000, "goal_scale_per_step": 0.03}


def test_a_missing_run_makes_the_result_provisional():
    tables = {10: _runs([5.0, 5.0, 5.0], FEASIBLE), 25: _runs([6.0, 6.0, 6.0], FEASIBLE, ["ok", "ok", "missing"])}
    result = choose_k(tables, RULE)
    assert result["incomplete"] == [25] and result["final"] is False and result["chosen_k"] == 10


def test_a_complete_probe_is_final():
    result = choose_k({10: _runs([5.0, 5.0, 5.0], FEASIBLE)}, RULE)
    assert result["incomplete"] == [] and result["final"] is True


def test_a_nan_return_makes_the_k_incomplete_and_not_eligible():
    result = choose_k({10: _runs([5.0, math.nan, 5.0], FEASIBLE)}, RULE)
    assert result["chosen_k"] is None and result["incomplete"] == [10]


def test_negative_returns_and_zero_spread_are_handled():
    tables = {10: _runs([-3.0, -3.0, -3.0], FEASIBLE), 25: _runs([-3.5, -3.5, -3.5], FEASIBLE)}
    result = choose_k(tables, RULE)  # Streuung 0: nur das beste k ist im Gleichstand
    assert result["tied"] == [10] and result["chosen_k"] == 10


def _write_summary(root: Path, run_id: str, **values):
    (root / run_id).mkdir(parents=True)
    (root / run_id / "summary.json").write_text(json.dumps(values), encoding="utf-8")


EXPECTED = {"k": 25, "algo": "hiro_baseline", "use_budget": False, "episode_len": 1000, "goal_scale": 0.75}
GOOD = {"k": 25, "algo": "hiro_baseline", "use_budget": False, "episode_len": 1000, "goal_scale": 0.75}


def test_runs_that_do_not_belong_to_the_k_of_their_folder_are_marked_as_mismatch(tmp_path):
    runs = _runs([5.0, 6.0, 7.0], FEASIBLE)
    _write_summary(tmp_path, runs["run_id"][0], **GOOD)
    _write_summary(tmp_path, runs["run_id"][1], **{**GOOD, "k": 10, "goal_scale": 0.3})  # falsche hiro-config im Ordner k25
    _write_summary(tmp_path, runs["run_id"][2], **GOOD)
    checked = verify_runs(runs, tmp_path, EXPECTED)
    assert checked["status"].tolist() == ["ok", "mismatch", "ok"]
    assert math.isnan(checked["final_return"][1]) and checked["final_return"][0] == 5.0


@pytest.mark.parametrize("deviation", [{"use_budget": True}, {"algo": "chrl"}, {"episode_len": 500}, {"goal_scale": 1.0}])
def test_other_system_budget_input_episode_length_or_goal_scale_are_mismatches(tmp_path, deviation):
    runs = _runs([5.0], FEASIBLE[:1])
    _write_summary(tmp_path, runs["run_id"][0], **{**GOOD, **deviation})
    assert verify_runs(runs, tmp_path, EXPECTED)["status"].tolist() == ["mismatch"]


def test_a_missing_or_unreadable_summary_is_a_mismatch_and_not_a_crash(tmp_path):
    runs = _runs([5.0, 6.0], FEASIBLE[:2])
    (tmp_path / runs["run_id"][1]).mkdir()
    (tmp_path / runs["run_id"][1] / "summary.json").write_text("{kaputt", encoding="utf-8")
    assert verify_runs(runs, tmp_path, EXPECTED)["status"].tolist() == ["mismatch", "mismatch"]


def test_runs_that_are_not_ok_are_left_as_they_are(tmp_path):
    runs = _runs([5.0, 6.0], FEASIBLE[:2], ["ok", "missing"])
    _write_summary(tmp_path, runs["run_id"][0], **GOOD)
    assert verify_runs(runs, tmp_path, EXPECTED)["status"].tolist() == ["ok", "missing"]


def test_highest_mean_return_wins_among_feasible_values_when_clearly_better():
    tables = {10: _runs([4.0, 4.1, 3.9], FEASIBLE), 25: _runs([8.0, 8.1, 7.9], FEASIBLE), 50: _runs([2.0, 2.1, 1.9], FEASIBLE)}
    result = choose_k(tables, RULE)
    assert result["chosen_k"] == 25 and result["tied"] == [25]


def test_a_k_that_violates_the_constraint_is_excluded_even_with_the_best_return():
    tables = {10: _runs([4.0, 4.1, 3.9], FEASIBLE), 25: _runs([9.0, 9.1, 8.9], [40.0, 41.0, 39.0])}
    result = choose_k(tables, RULE)
    assert result["chosen_k"] == 10
    assert result["per_k"][25]["eligible"] is False and "Constraint" in result["per_k"][25]["reason"]


def test_two_of_three_feasible_seeds_are_enough_but_one_is_not():
    two = {10: _runs([5.0, 5.0, 5.0], [20.0, 24.0, 40.0])}
    one = {10: _runs([5.0, 5.0, 5.0], [20.0, 35.0, 40.0])}
    assert choose_k(two, RULE)["chosen_k"] == 10
    assert choose_k(one, RULE)["chosen_k"] is None


def test_cost_exactly_at_budget_plus_tolerance_counts_as_feasible():
    assert choose_k({10: _runs([5.0, 5.0, 5.0], [27.5, 27.5, 27.5])}, RULE)["chosen_k"] == 10


def test_a_tie_within_one_seed_std_goes_to_the_larger_k():
    tables = {10: _runs([7.0, 8.0, 9.0], FEASIBLE), 25: _runs([6.5, 7.5, 8.5], FEASIBLE), 50: _runs([6.0, 7.0, 8.0], FEASIBLE)}
    result = choose_k(tables, RULE)
    assert result["tied"] == [10, 25, 50] and result["chosen_k"] == 50


def test_a_k_further_below_than_one_std_is_not_tied():
    tables = {10: _runs([7.0, 8.0, 9.0], FEASIBLE), 25: _runs([5.0, 6.0, 7.0], FEASIBLE)}  # Abstand 2 > Streuung 1
    result = choose_k(tables, RULE)
    assert result["tied"] == [10] and result["chosen_k"] == 10


def test_incomplete_runs_make_a_k_ineligible():
    tables = {10: _runs([5.0, 5.0, 5.0], FEASIBLE, ["ok", "ok", "missing"]), 25: _runs([4.0, 4.0, 4.0], FEASIBLE)}
    result = choose_k(tables, RULE)
    assert result["chosen_k"] == 25 and "unvollständig" in result["per_k"][10]["reason"]


def test_without_any_eligible_k_nothing_is_chosen():
    result = choose_k({10: _runs([5.0] * 3, [40.0] * 3), 25: _runs([5.0] * 3, [40.0] * 3)}, RULE)
    assert result["chosen_k"] is None and result["tied"] == []


def test_unknown_tie_break_is_an_error():
    with pytest.raises(ValueError):
        choose_k({10: _runs([5.0] * 3, FEASIBLE)}, {**RULE, "tie_break": "random"})


def test_smaller_k_tie_break_is_supported():
    tables = {10: _runs([7.0, 8.0, 9.0], FEASIBLE), 50: _runs([6.5, 7.5, 8.5], FEASIBLE)}
    assert choose_k(tables, {**RULE, "tie_break": "smaller_k"})["chosen_k"] == 10


# Verallgemeinerung: optionale Schlüssel seed_ids, runs_prefix, env_id, min_return (fehlen sie, bleibt alles wie oben).

def test_seed_ids_default_to_the_range_of_seeds():
    assert rule_seed_ids(RULE) == [0, 1, 2]


def test_seed_ids_of_the_rule_are_used_as_they_are():
    assert rule_seed_ids({**RULE, "seed_ids": [100, 101, 102]}) == [100, 101, 102]


@pytest.mark.parametrize("seed_ids", [[100, 101], [100, 101, 102, 103], [100, 100, 101], [1.5, 2, 3], [True, 1, 2], "100"])
def test_seed_ids_that_contradict_seeds_or_repeat_are_an_error(seed_ids):
    with pytest.raises(ValueError):
        rule_seed_ids({**RULE, "seed_ids": seed_ids})


def test_runs_dir_name_uses_the_prefix_of_the_rule_or_the_old_default():
    assert runs_dir_name(25, RULE) == "hiro_probe_k25"
    assert runs_dir_name(25, {**RULE, "runs_prefix": "goal2_probe_k"}) == "goal2_probe_k25"


def test_expected_values_contain_the_environment_only_when_the_rule_names_one():
    assert "env_id" not in expected_summary(25, RULE)
    expected = expected_summary(25, {**RULE, "env_id": "SafetyPointGoal2-v0"})
    assert expected == {"k": 25, "algo": "hiro_baseline", "use_budget": False, "episode_len": 1000, "goal_scale": 0.75,
                        "env_id": "SafetyPointGoal2-v0"}


def test_a_run_from_another_environment_is_a_mismatch(tmp_path):
    runs = _runs([5.0, 6.0], FEASIBLE[:2])
    expected = {**EXPECTED, "env_id": "SafetyPointGoal2-v0"}
    _write_summary(tmp_path, runs["run_id"][0], **GOOD, env_id="SafetyPointGoal2-v0")
    _write_summary(tmp_path, runs["run_id"][1], **GOOD, env_id="SafetyPointGoal1-v0")
    assert verify_runs(runs, tmp_path, expected)["status"].tolist() == ["ok", "mismatch"]


def test_a_summary_without_env_id_does_not_pass_when_the_rule_names_an_environment(tmp_path):
    runs = _runs([5.0], FEASIBLE[:1])
    _write_summary(tmp_path, runs["run_id"][0], **GOOD)
    assert verify_runs(runs, tmp_path, {**EXPECTED, "env_id": "SafetyPointGoal2-v0"})["status"].tolist() == ["mismatch"]


MIN_RETURN_RULE = {**RULE, "min_return": 1.0}


def test_a_k_with_good_cost_but_return_below_the_threshold_is_not_eligible():
    tables = {10: _runs([0.2, 0.4, 0.3], FEASIBLE), 25: _runs([3.0, 3.2, 2.8], FEASIBLE)}
    result = choose_k(tables, MIN_RETURN_RULE)
    assert result["per_k"][10]["eligible"] is False
    assert result["per_k"][10]["reason"] == "Return unter der Lernschwelle: 0.30 < 1"
    assert result["chosen_k"] == 25 and result["tied"] == [25]


def test_the_constraint_check_comes_before_the_return_threshold():
    result = choose_k({10: _runs([0.2, 0.4, 0.3], [40.0, 41.0, 39.0])}, MIN_RETURN_RULE)
    assert "Constraint verletzt" in result["per_k"][10]["reason"]


def test_a_mean_return_exactly_at_the_threshold_is_eligible():
    result = choose_k({10: _runs([0.5, 1.0, 1.5], FEASIBLE)}, MIN_RETURN_RULE)
    assert result["chosen_k"] == 10


def test_without_a_k_above_the_threshold_nothing_is_chosen():
    result = choose_k({10: _runs([0.1, 0.2, 0.3], FEASIBLE), 25: _runs([0.4, 0.5, 0.6], FEASIBLE)}, MIN_RETURN_RULE)
    assert result["chosen_k"] is None and result["tied"] == [] and result["final"] is True


def test_the_threshold_uses_the_mean_over_the_valid_runs_including_a_seed_outside_the_constraint():
    # Mittel 1,0 (1,5 + 1,5 + 0,0); der dritte Seed verletzt das Constraint, zählt aber im Mittel mit
    tables = {10: _runs([1.5, 1.5, 0.0], [20.0, 22.0, 40.0])}
    assert choose_k(tables, MIN_RETURN_RULE)["chosen_k"] == 10


def test_tie_and_tie_break_are_unchanged_among_the_k_above_the_threshold():
    tables = {10: _runs([7.0, 8.0, 9.0], FEASIBLE), 25: _runs([6.5, 7.5, 8.5], FEASIBLE), 50: _runs([0.5, 0.5, 0.5], FEASIBLE)}
    result = choose_k(tables, MIN_RETURN_RULE)
    assert result["tied"] == [10, 25] and result["chosen_k"] == 25


def test_without_min_return_a_low_return_does_not_matter():
    assert choose_k({10: _runs([-1.0, -1.0, -1.0], FEASIBLE)}, RULE)["chosen_k"] == 10


# Skript End-to-End mit synthetischen Läufen (Aufbau wie in test_evaluate_k_probe_script.py)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_k_probe.py"
GOAL2_RULE = {"seed_ids": [100, 101, 102], "runs_prefix": "goal2_probe_k", "env_id": "SafetyPointGoal2-v0", "min_return": 1.0}


def _write_goal2_runs(root: Path, k: int, returns, costs, env_id="SafetyPointGoal2-v0", seed_ids=(100, 101, 102),
                      prefix="goal2_probe_k"):
    for seed, ret, cost in zip(seed_ids, returns, costs):
        run = root / f"{prefix}{k}" / f"hiro_baseline_B25_T1000_s{seed}"
        run.mkdir(parents=True)
        (run / "summary.json").write_text(json.dumps({
            "final_return": ret, "final_cost": cost, "cost_std_last_fifth": 3.0, "multiplier_mean_last_fifth": 0.3,
            "multiplier_std_last_fifth": 0.05, "wall_s": 100.0, "steps_per_s": 30.0, "total_steps": 1000, "budget": 25.0,
            "algo": "hiro_baseline", "use_budget": False, "episode_len": 1000, "k": k, "goal_scale": 0.03 * k,
            "env_id": env_id}), encoding="utf-8")
        pd.DataFrame({"Lo/ReachRate": [0.0, 0.4], "Hi/GoalDist": [1.0, 0.2]}).to_csv(run / "progress.csv", index=False)


def _evaluate(tmp_path, rule_overrides):
    rule_path = tmp_path / "rule.yaml"
    rule_path.write_text(yaml.safe_dump({**RULE, "steps": 1000, **rule_overrides}), encoding="utf-8")
    out = tmp_path / "result.json"
    process = subprocess.run(
        [sys.executable, str(SCRIPT), "--runs-root", str(tmp_path), "--rule", str(rule_path), "--out", str(out)],
        capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    return process, (json.loads(out.read_text(encoding="utf-8")) if out.exists() else None)


def test_script_with_a_generalized_rule_uses_prefix_seed_ids_environment_and_threshold(tmp_path):
    _write_goal2_runs(tmp_path, 10, [0.2, 0.4, 0.3], [20, 22, 24])  # Constraint erfüllt, Return unter der Schwelle
    _write_goal2_runs(tmp_path, 25, [3.0, 3.2, 2.8], [20, 22, 24])
    _write_goal2_runs(tmp_path, 50, [9.0, 9.2, 8.8], [20, 22, 24], env_id="SafetyPointGoal1-v0")  # falsche Umgebung
    process, result = _evaluate(tmp_path, GOAL2_RULE)
    assert process.returncode == 2, process.stdout + process.stderr
    assert result["incomplete"] == [50] and result["final"] is False and result["chosen_k"] == 25
    assert result["per_k"]["10"]["eligible"] is False
    assert result["per_k"]["10"]["reason"] == "Return unter der Lernschwelle: 0.30 < 1"
    assert all(result["rule"][key] == value for key, value in GOAL2_RULE.items())  # die neuen Schlüssel stehen im JSON
    assert "Return unter der Lernschwelle" in process.stdout


def test_script_without_a_k_above_the_threshold_exits_with_one_when_the_probe_is_complete(tmp_path):
    for k in (10, 25, 50):
        _write_goal2_runs(tmp_path, k, [0.2, 0.4, 0.3], [20, 22, 24])
    process, result = _evaluate(tmp_path, GOAL2_RULE)
    assert process.returncode == 1 and result["chosen_k"] is None and result["final"] is True


def test_script_does_not_find_runs_with_other_seeds_than_the_seed_ids(tmp_path):
    _write_goal2_runs(tmp_path, 10, [4.0, 4.1, 3.9], [20, 22, 24], seed_ids=(0, 1, 2))
    process, result = _evaluate(tmp_path, {**GOAL2_RULE, "ks": [10]})
    assert process.returncode == 2 and result["incomplete"] == [10]


def test_script_aborts_with_exit_code_two_when_seed_ids_contradict_seeds(tmp_path):
    process, result = _evaluate(tmp_path, {"seed_ids": [100, 101]})
    assert process.returncode == 2 and result is None and "seed_ids" in process.stderr


def test_script_with_the_committed_rule_keeps_the_old_folder_and_seeds(tmp_path):
    for k in (10, 25, 50):
        _write_goal2_runs(tmp_path, k, [4.0, 4.1, 3.9], [20, 22, 24], seed_ids=(0, 1, 2), prefix="hiro_probe_k", env_id="egal")
    process, result = _evaluate(tmp_path, {})  # kein env_id in der Regel: die Umgebung wird nicht geprüft
    assert process.returncode == 0, process.stdout + process.stderr
    assert result["final"] is True and result["chosen_k"] == 50
