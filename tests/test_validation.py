import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from chrl.analysis.validation import compare_to_reference

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
RULE = {"budget": 25.0, "cost_tolerance": 2.5, "min_feasible_fraction": 0.8, "min_return_ratio": 0.7,
        "n_boot": 2000, "alpha": 0.05, "bootstrap_seed": 0}
RETURNS = [9.0, 10.0, 11.0, 8.0, 12.0]
COSTS = [20.0, 22.0, 18.0, 24.0, 21.0]
# Streuung wie in den Pilotdaten (SACLag 2e-6): 3,6 bis 15,5. Hier überlappen auch stark abweichende Intervalle.
WIDE_RETURNS = [6.28, 15.52, 12.37, 8.54, 3.61]


def _frame(system, returns, costs, statuses=None):
    statuses = statuses or ["ok"] * len(returns)
    rows = [
        {"run_id": f"{system}_B25_T1000_s{i}", "algo": system, "seed": i, "status": s,
         "final_return": r if s == "ok" else np.nan, "final_cost": c if s == "ok" else np.nan}
        for i, (r, c, s) in enumerate(zip(returns, costs, statuses))
    ]
    return pd.DataFrame(rows)


def test_identical_distributions_pass():
    result = compare_to_reference(_frame("own", RETURNS, COSTS), _frame("ref", RETURNS, COSTS), RULE)
    assert result["passed"] and result["return_ci_overlap"] and result["cost_ci_overlap"]
    assert result["return_ratio_ok"] and result["own_feasible_seeds"] == 5 and not result["incomplete"]


def test_shifted_return_fails():
    shifted = [r + 8.0 for r in RETURNS]  # etwa fünf Standardabweichungen
    result = compare_to_reference(_frame("own", shifted, COSTS), _frame("ref", RETURNS, COSTS), RULE)
    assert not result["return_ci_overlap"] and result["cost_ci_overlap"] and not result["passed"]


def test_shifted_cost_fails():
    shifted = [c - 12.0 for c in COSTS]
    result = compare_to_reference(_frame("own", RETURNS, shifted), _frame("ref", RETURNS, COSTS), RULE)
    assert not result["cost_ci_overlap"] and not result["passed"]


def test_return_far_below_the_reference_fails_even_when_the_intervals_overlap():
    weak = [r * 0.6 for r in WIDE_RETURNS]
    result = compare_to_reference(_frame("own", weak, COSTS), _frame("ref", WIDE_RETURNS, COSTS), RULE)
    assert result["return_ci_overlap"] and not result["return_ratio_ok"] and not result["passed"]
    assert result["effect"]["return_ratio"] == pytest.approx(0.6)


def test_return_above_the_floor_passes():
    result = compare_to_reference(_frame("own", [r * 0.8 for r in WIDE_RETURNS], COSTS),
                                  _frame("ref", WIDE_RETURNS, COSTS), RULE)
    assert result["return_ratio_ok"] and result["passed"]


def test_too_few_feasible_seeds_fails_even_when_intervals_overlap():
    costs = [28.0, 29.0, 30.0, 20.0, 21.0]  # nur 2 von 5 bis 27,5
    result = compare_to_reference(_frame("own", RETURNS, costs), _frame("ref", RETURNS, costs), RULE)
    assert result["cost_ci_overlap"] and result["own_feasible_seeds"] == 2 and not result["passed"]


def test_required_feasible_seeds_scale_with_the_number_of_own_seeds():
    ref = _frame("ref", RETURNS, COSTS)
    returns10 = RETURNS * 2

    def costs10(infeasible):
        return [30.0] * infeasible + [21.0] * (10 - infeasible)

    assert compare_to_reference(_frame("own", returns10, costs10(2)), ref, RULE)["passed"]  # 8 von 10
    seven = compare_to_reference(_frame("own", returns10, costs10(3)), ref, RULE)  # 7 von 10
    assert seven["own_feasible_seeds"] == 7 and not seven["passed"]


def test_missing_seed_marks_incomplete_and_cannot_pass():
    own = _frame("own", RETURNS, COSTS, statuses=["ok", "ok", "ok", "ok", "missing"])
    result = compare_to_reference(own, _frame("ref", RETURNS, COSTS), RULE)
    assert result["incomplete"] and not result["passed"]
    assert any("ohne gültige Daten" in reason for reason in result["reasons"])


def test_nan_rows_are_reported_not_averaged():
    own = _frame("own", RETURNS, COSTS, statuses=["ok", "ok", "ok", "ok", "corrupt"])
    result = compare_to_reference(own, _frame("ref", RETURNS, COSTS), RULE)
    low, high = result["return_ci_own"]
    assert np.isfinite(low) and np.isfinite(high)
    assert result["own_feasible_seeds"] == 4


def test_no_valid_run_at_all_is_an_error_not_a_pass():
    own = _frame("own", RETURNS, COSTS, statuses=["missing"] * 5)
    with pytest.raises(ValueError):
        compare_to_reference(own, _frame("ref", RETURNS, COSTS), RULE)


def test_registered_rule_values():
    rule = yaml.safe_load((CONFIGS / "validation_rule.yaml").read_text(encoding="utf-8"))
    assert (rule["budget"], rule["cost_tolerance"]) == (25.0, 2.5)
    assert (rule["min_feasible_fraction"], rule["min_return_ratio"]) == (0.8, 0.7)
    assert (rule["n_boot"], rule["alpha"]) == (10_000, 0.05)


def test_effect_sizes_are_reported():
    same = compare_to_reference(_frame("own", RETURNS, COSTS), _frame("ref", RETURNS, COSTS), RULE)
    assert same["effect"] == {"return_ratio": 1.0, "cost_difference": 0.0}


def test_runs_with_another_agent_config_are_marked_as_mismatch(tmp_path):
    from chrl.analysis.validation import check_run_config

    frame = _frame("own", RETURNS, COSTS)
    for run_id in frame["run_id"]:
        (tmp_path / run_id).mkdir()
        (tmp_path / run_id / "agent_config.json").write_text(json.dumps({"config_hash": "good"}), encoding="utf-8")
    (tmp_path / frame["run_id"][1] / "agent_config.json").write_text(json.dumps({"config_hash": "other"}), encoding="utf-8")
    (tmp_path / frame["run_id"][2] / "agent_config.json").unlink()
    checked = check_run_config(frame, tmp_path, "good")
    assert checked["status"].tolist() == ["ok", "mismatch", "mismatch", "ok", "ok"]
    assert checked["final_return"].isna().tolist() == [False, True, True, False, False]
