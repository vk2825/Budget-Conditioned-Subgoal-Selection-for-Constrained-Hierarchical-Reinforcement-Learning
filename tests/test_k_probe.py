import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from chrl.analysis.k_probe import choose_k, verify_runs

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
