import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from chrl.analysis.overshoot_pilot import choose_limit_fraction, expected_summary, runs_dir_name
from chrl.launch.matrix import expand_matrix

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "evaluate_overshoot_pilot.py"
RULE = yaml.safe_load((REPO / "configs" / "overshoot_pilot_rule.yaml").read_text(encoding="utf-8"))
BUDGET = RULE["budget"]


def _runs(frac, returns, overshoots, seeds=(300, 301, 302)):
    return pd.DataFrame({"frac": frac, "seed": list(seeds), "final_return": returns, "final_overshoot": overshoots})


def _limit(frac):
    """Obergrenze für final_overshoot bei diesem f (tolerance * f * B)."""
    return RULE["tolerance"] * frac * BUDGET


def _all(*parts):
    return pd.concat(parts, ignore_index=True)


def test_committed_rule_has_the_registered_values():
    assert RULE == {
        "system": "hiro_baseline", "env_id": "SafetyPointGoal1-v0", "budget": 25.0, "episode_len": 1000,
        "fractions": [0.1, 0.2, 0.4], "seeds": [300, 301, 302], "steps": 1_000_000, "k": 25, "goal_scale": 0.75,
        "budget_floor": -1.0, "runs_prefix": "overshoot_pilot_f", "tolerance": 1.5, "min_seeds_ok": 2, "min_return": 3.0}


def test_chooses_smallest_admissible():
    # f=0,1: zwei von drei Seeds über der Grenze 3,75; f=0,2 und f=0,4 sind zulässig, gewählt wird das kleinere
    runs = _all(_runs(0.1, [5.0, 5.0, 5.0], [9.0, 8.0, 1.0]),
                _runs(0.2, [5.0, 5.0, 5.0], [2.0, 3.0, 4.0]),
                _runs(0.4, [6.0, 6.0, 6.0], [2.0, 3.0, 4.0]))
    result = choose_limit_fraction(runs, RULE)
    assert result["chosen"] == 0.2
    assert result["per_frac"][0.1]["admissible"] is False and result["per_frac"][0.1]["n_ok"] == 1
    assert result["per_frac"][0.2] == {**result["per_frac"][0.2], "n_ok": 3, "mean_return": 5.0, "admissible": True}
    assert result["per_frac"][0.4]["admissible"] is True
    assert result["final"] is True and result["incomplete"] == []


def test_none_admissible_returns_none():
    runs = _all(*(_runs(f, [5.0, 5.0, 5.0], [50.0, 60.0, 70.0]) for f in RULE["fractions"]))
    result = choose_limit_fraction(runs, RULE)
    assert result["chosen"] is None
    assert not any(info["admissible"] for info in result["per_frac"].values())


def test_return_below_min_not_admissible():
    # Grenze überall eingehalten, aber das kleinste f lernt nicht (Mittel 2,0 < 3,0): das nächste zulässige wird gewählt
    runs = _all(_runs(0.1, [2.0, 2.0, 2.0], [0.5, 0.5, 0.5]),
                _runs(0.2, [4.0, 4.0, 4.0], [0.5, 0.5, 0.5]),
                _runs(0.4, [4.0, 4.0, 4.0], [0.5, 0.5, 0.5]))
    result = choose_limit_fraction(runs, RULE)
    assert result["per_frac"][0.1]["admissible"] is False and result["chosen"] == 0.2


def test_mean_return_exactly_at_min_return_is_admissible():
    runs = _runs(0.1, [2.0, 3.0, 4.0], [0.5, 0.5, 0.5])
    assert choose_limit_fraction(runs, RULE)["chosen"] == 0.1


def test_mean_return_counts_all_valid_seeds_including_one_outside_the_limit():
    # Seed 302 hält die Grenze nicht ein, zählt aber im Mittel (3,0 + 3,0 + 3,0 = 3,0)
    runs = _runs(0.1, [3.0, 3.0, 3.0], [1.0, 2.0, 99.0])
    result = choose_limit_fraction(runs, RULE)
    assert result["chosen"] == 0.1 and result["per_frac"][0.1]["n_ok"] == 2 and result["per_frac"][0.1]["mean_return"] == 3.0


@pytest.mark.parametrize("frac", [0.1, 0.2, 0.4])
def test_overshoot_exactly_at_the_limit_counts_as_within(frac):
    boundary = _limit(frac)
    runs = _runs(frac, [5.0, 5.0, 5.0], [boundary, boundary, boundary * 1.01])
    result = choose_limit_fraction(runs, RULE)
    assert result["per_frac"][frac]["n_ok"] == 2 and result["chosen"] == frac


def test_the_boundary_value_written_as_a_literal_is_within_despite_float_noise():
    assert _limit(0.2) == pytest.approx(7.5)
    runs = _runs(0.2, [5.0, 5.0, 5.0], [7.5, 7.5, 7.5])
    assert choose_limit_fraction(runs, RULE)["per_frac"][0.2]["n_ok"] == 3


def test_two_of_three_seeds_are_enough_but_one_is_not():
    two = _runs(0.1, [5.0] * 3, [1.0, 2.0, 50.0])
    one = _runs(0.1, [5.0] * 3, [1.0, 50.0, 60.0])
    assert choose_limit_fraction(two, RULE)["chosen"] == 0.1
    assert choose_limit_fraction(one, RULE)["chosen"] is None


def test_a_fraction_with_missing_seeds_is_not_admissible_and_the_result_is_provisional():
    runs = _all(_runs(0.1, [5.0, 5.0], [1.0, 1.0], seeds=(300, 301)), _runs(0.2, [5.0] * 3, [1.0] * 3))
    result = choose_limit_fraction(runs, RULE)
    assert result["chosen"] == 0.2 and result["final"] is False
    assert result["incomplete"] == [0.1, 0.4]  # 0,4 hat gar keine Läufe
    assert math.isnan(result["per_frac"][0.4]["mean_return"]) and result["per_frac"][0.4]["n_ok"] == 0


def test_a_non_finite_value_is_an_error_not_a_silent_choice():
    runs = _runs(0.1, [5.0, 5.0, math.nan], [1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="nicht endlich"):
        choose_limit_fraction(runs, RULE)


def test_missing_columns_are_an_error():
    with pytest.raises(ValueError, match="final_overshoot"):
        choose_limit_fraction(_runs(0.1, [5.0] * 3, [1.0] * 3).drop(columns="final_overshoot"), RULE)


def test_a_fraction_that_is_not_a_candidate_is_an_error():
    with pytest.raises(ValueError, match="0.3"):
        choose_limit_fraction(_runs(0.3, [5.0] * 3, [1.0] * 3), RULE)


def test_runs_dir_name_avoids_float_noise():
    assert [runs_dir_name(f, RULE) for f in RULE["fractions"]] == [
        "overshoot_pilot_f10", "overshoot_pilot_f20", "overshoot_pilot_f40"]
    assert runs_dir_name(0.3, RULE) == "overshoot_pilot_f30"  # 0,3 * 100 ist 30,000000000000004
    with pytest.raises(ValueError):
        runs_dir_name(0.123, RULE)


def test_expected_summary_names_system_budget_environment_and_episode_length():
    assert expected_summary(RULE) == {"algo": "hiro_baseline", "use_budget": False, "episode_len": 1000,
                                      "env_id": "SafetyPointGoal1-v0",
                                      "k": 25}


def test_rule_agrees_with_the_hierarchy_config_of_the_main_sweep():
    hiro = yaml.safe_load((REPO / "configs" / "hiro_k25.yaml").read_text(encoding="utf-8"))
    assert hiro["k"] == RULE["k"] and math.isclose(hiro["goal_scale"], RULE["goal_scale"])


# Konfiguration

def test_sweep_pilot_config_has_only_baseline():
    config = yaml.safe_load((REPO / "configs" / "sweep_overshoot_pilot.yaml").read_text(encoding="utf-8"))
    assert config["systems"] == ["hiro_baseline"]
    assert config["cells"] == [{"budget": 25, "episode_len": 1000}]
    assert config["seeds"] == [300, 301, 302] == RULE["seeds"]
    runs = expand_matrix(config)
    assert [r.run_id for r in runs] == [f"hiro_baseline_B25_T1000_s{seed}" for seed in (300, 301, 302)]


def test_pilot_seeds_are_disjoint_from_the_other_registered_seeds():
    configs = REPO / "configs"
    others = set(yaml.safe_load((configs / "sweep.yaml").read_text(encoding="utf-8"))["seeds"])
    others |= set(yaml.safe_load((configs / "goal2_probe.yaml").read_text(encoding="utf-8"))["seeds"])
    others |= set(range(3))  # k-Vergleich
    assert not set(RULE["seeds"]) & others


# Skript End-to-End mit synthetischen Läufen

def _write_runs(root: Path, frac, returns, overshoots, skip=(), summary_overrides=None, hiro_overrides=None, steps=1_000_000):
    prefix = runs_dir_name(frac, RULE)
    for seed, ret, over in zip(RULE["seeds"], returns, overshoots):
        if seed in skip:
            continue
        run = root / prefix / f"hiro_baseline_B25_T1000_s{seed}"
        run.mkdir(parents=True)
        (run / "summary.json").write_text(json.dumps({
            "final_return": ret, "final_cost": 20.0, "final_overshoot": over, "total_steps": steps, "budget": 25.0,
            "algo": "hiro_baseline", "use_budget": False, "episode_len": 1000, "env_id": "SafetyPointGoal1-v0",
            "seed": seed, "k": 25, "goal_scale": 0.75, **(summary_overrides or {})}), encoding="utf-8")
        (run / "hiro_config.json").write_text(json.dumps({
            "cost_signal": "overshoot", "overshoot_limit_frac": frac, "budget_floor": -1.0, **(hiro_overrides or {})}),
            encoding="utf-8")


def _evaluate(tmp_path, rule=None):
    rule_path = tmp_path / "rule.yaml"
    rule_path.write_text(yaml.safe_dump({**RULE, **(rule or {})}), encoding="utf-8")
    out = tmp_path / "result.json"
    process = subprocess.run(
        [sys.executable, str(SCRIPT), "--runs-root", str(tmp_path), "--rule", str(rule_path), "--out", str(out)],
        capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    return process, (json.loads(out.read_text(encoding="utf-8")) if out.exists() else None)


def _write_complete(tmp_path):
    _write_runs(tmp_path, 0.1, [5.0] * 3, [9.0, 8.0, 1.0])  # Grenze verletzt
    _write_runs(tmp_path, 0.2, [5.0] * 3, [2.0, 3.0, 4.0])
    _write_runs(tmp_path, 0.4, [6.0] * 3, [2.0, 3.0, 4.0])


def test_script_with_complete_runs_chooses_and_writes_json(tmp_path):
    _write_complete(tmp_path)
    process, result = _evaluate(tmp_path)
    assert process.returncode == 0, process.stdout + process.stderr
    assert result["chosen"] == 0.2 and result["final"] is True and result["incomplete"] == []
    assert result["per_frac"]["0.2"]["admissible"] is True and result["per_frac"]["0.1"]["admissible"] is False
    assert result["rule"] == RULE
    assert len(result["runs"]) == 9 and {"frac", "seed", "final_return", "final_overshoot"} <= set(result["runs"][0])
    assert "Gewählt: 0.2" in process.stdout


def test_missing_runs_exit_code_2(tmp_path):
    _write_runs(tmp_path, 0.1, [5.0] * 3, [1.0] * 3)
    _write_runs(tmp_path, 0.2, [5.0] * 3, [1.0] * 3, skip=(302,))
    process, result = _evaluate(tmp_path)  # 0,4 fehlt ganz, bei 0,2 fehlt ein Seed
    assert process.returncode == 2, process.stdout + process.stderr
    assert result["final"] is False and result["incomplete"] == [0.2, 0.4] and result["chosen"] == 0.1
    assert "VORLÄUFIG" in process.stdout


def test_script_without_admissible_fraction_exits_with_one_and_a_clear_message(tmp_path):
    for f in RULE["fractions"]:
        _write_runs(tmp_path, f, [5.0] * 3, [60.0] * 3)
    process, result = _evaluate(tmp_path)
    assert process.returncode == 1, process.stdout + process.stderr
    assert result["chosen"] is None and result["final"] is True
    assert "Kein f zulässig" in process.stdout


@pytest.mark.parametrize("summary_overrides, hiro_overrides", [
    ({"use_budget": True}, None), ({"algo": "chrl"}, None), ({"env_id": "SafetyPointGoal2-v0"}, None),
    ({"episode_len": 500}, None), ({"budget": 10.0}, None), ({"total_steps": 999_999}, None), ({"seed": 5}, None),
    ({"final_overshoot": float("nan")}, None), ({"final_return": None}, None),
    ({"k": 10, "goal_scale": 0.3}, None), ({"k": 10}, None), ({"goal_scale": 2.0}, None), ({"k": None}, None),
    ({"goal_scale": None}, None), (None, {"budget_floor": None}), (None, {"budget_floor": -0.5}),
    (None, {"cost_signal": "expected"}), (None, {"overshoot_limit_frac": 0.3})])
def test_a_run_that_does_not_belong_to_the_candidate_makes_the_result_provisional(tmp_path, summary_overrides, hiro_overrides):
    _write_runs(tmp_path, 0.1, [5.0] * 3, [1.0] * 3, summary_overrides=summary_overrides, hiro_overrides=hiro_overrides)
    _write_runs(tmp_path, 0.2, [5.0] * 3, [1.0] * 3)
    _write_runs(tmp_path, 0.4, [5.0] * 3, [1.0] * 3)
    process, result = _evaluate(tmp_path)
    assert process.returncode == 2, process.stdout + process.stderr
    assert result["incomplete"] == [0.1] and result["chosen"] == 0.2 and result["final"] is False


def test_a_run_with_the_default_hierarchy_config_k10_is_rejected_with_the_reason(tmp_path):
    # hiro.yaml (Standard von run_sweep.py): k 10, goal_scale 2,0 passen nicht zum Point (Eintrag 37)
    _write_runs(tmp_path, 0.1, [5.0] * 3, [1.0] * 3, summary_overrides={"k": 10, "goal_scale": 2.0})
    _write_runs(tmp_path, 0.2, [5.0] * 3, [1.0] * 3)
    _write_runs(tmp_path, 0.4, [5.0] * 3, [1.0] * 3)
    process, result = _evaluate(tmp_path)
    assert process.returncode == 2 and result["incomplete"] == [0.1]
    assert {p["reason"] for p in result["problems"] if p["frac"] == 0.1} == {"k ist 10, erwartet 25"}


def test_a_missing_hiro_config_or_unreadable_summary_is_not_a_crash(tmp_path):
    _write_complete(tmp_path)
    (tmp_path / "overshoot_pilot_f10" / "hiro_baseline_B25_T1000_s300" / "hiro_config.json").unlink()
    (tmp_path / "overshoot_pilot_f40" / "hiro_baseline_B25_T1000_s300" / "summary.json").write_text("{kaputt", encoding="utf-8")
    process, result = _evaluate(tmp_path)
    assert process.returncode == 2 and result["incomplete"] == [0.1, 0.4]
    assert "Traceback" not in process.stderr


def test_script_aborts_with_exit_code_two_on_an_inconsistent_rule(tmp_path):
    _write_complete(tmp_path)
    process, result = _evaluate(tmp_path, {"fractions": [0.1, 0.1]})
    assert process.returncode == 2 and result is None


def test_script_deletes_an_old_result_before_failing(tmp_path):
    _write_complete(tmp_path)
    (tmp_path / "result.json").write_text("{}", encoding="utf-8")
    process, result = _evaluate(tmp_path, {"min_seeds_ok": 5})
    assert process.returncode == 2 and result is None
