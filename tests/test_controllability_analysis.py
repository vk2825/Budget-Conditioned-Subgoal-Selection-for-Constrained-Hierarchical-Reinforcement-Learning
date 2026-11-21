"""Steuerbarkeitstest (Plan 7, Task 3): Auswertung mit den vorab festgelegten Urteilen V0 bis V2.

Alle Zahlen sind synthetisch und so gewählt, dass sich Mittel, Frontier und Intervalle von Hand nachrechnen lassen.
Jeder Arm bekommt je Lauf zwei Episoden mit `ret ± 0,1`, damit der Lauf-Mittelwert genau der Sollwert ist.
"""
import json
import math
from pathlib import Path

import pandas as pd
import pytest

from chrl.analysis.controllability import (
    cell_arm_table, frontier_gain, load_probe, validate_verdicts, verdicts, write_report)
from chrl.eval.controllability import RESULT_COLUMNS, write_manifest

N_EPISODES = 2
SEEDS = [0, 1, 2]
VERDICT_RULE = {"alpha": 0.05, "validity_min_return_ratio": 0.5,
                "control_min_cost_reduction_frac_of_budget": 0.25, "control_max_return_loss_ratio": 0.5,
                "v2_min_valid_fraction": 0.5}


def _rule(weights=(0.0, 1.0, 4.0), budgets=(10,), seeds=SEEDS):
    arms = [{"name": "stay", "kind": "stay"}]
    arms += [{"name": f"repel_w{w:g}", "kind": "repel", "weight": float(w)} for w in weights]
    arms.append({"name": "repel_budget", "kind": "repel_budget", "weight_max": 4.0})
    return {"systems": ["hiro_baseline"], "cells": [{"budget": b, "episode_len": 1000} for b in budgets], "seed_ids": list(seeds),
            "n_episodes": N_EPISODES, "seed_base": 1_000_000, "repulsion": {"margin": 0.5}, "arms": arms, "verdicts": dict(VERDICT_RULE)}


def _run_frame(budget, seed, stats, n=N_EPISODES):
    """Ein Lauf: `stats` bildet den Armnamen auf (Return, Kosten) ab (Mittel je Lauf)."""
    rows = []
    for arm, (ret, cost) in stats.items():
        for i in range(n):
            sign = 1 if i % 2 == 0 else -1
            rows.append({"run": f"hiro_baseline_B{budget}_T1000_s{seed}", "system": "hiro_baseline", "budget": float(budget),
                         "episode_len": 1000, "seed": seed, "arm": arm, "episode": i, "reset_seed": 1_000_000 + i,
                         "ret": ret + 0.1 * sign, "cost": cost + 0.1 * sign, "length": 1000, "satisfied": float(cost <= budget)})
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


# Standardwerte je Arm (Return, Kosten); die festen Arme liegen auf einer Linie, der Budget-Arm genau darauf.
BASE = {"stay": (0.0, 2.0), "repel_w0": (10.0, 20.0), "repel_w1": (7.0, 10.0), "repel_w4": (3.0, 4.0),
        "repel_budget": (8.5, 15.0), "trained": (10.0, 18.0)}


def _frame(budget=10, seeds=SEEDS, **per_arm):
    """Alle Läufe einer Zelle; `per_arm` überschreibt Arme (Argumentname wie der Arm): Tupel oder Liste von Tupeln je Seed."""
    frames = []
    for index, seed in enumerate(seeds):
        stats = dict(BASE)
        for arm, value in per_arm.items():
            stats[arm] = value[index] if isinstance(value, list) else value
        frames.append(_run_frame(budget, seed, stats))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- Zellen-Tabelle


def test_cell_arm_table_has_means_and_t_intervals_over_runs():
    df = _frame(repel_w0=[(10.0, 20.0), (12.0, 20.0), (14.0, 20.0)])
    table = cell_arm_table(df, _rule())
    row = table[(table["cell"] == "B10") & (table["arm"] == "repel_w0")].iloc[0]
    assert row["n_runs"] == 3
    assert row["ret"] == pytest.approx(12.0)
    # Student-t mit 2 Freiheitsgraden: 4,3027 * s / sqrt(3), s = 2
    assert row["ret_low"] == pytest.approx(12.0 - 4.3027 * 2 / math.sqrt(3), abs=1e-3)
    assert row["ret_high"] == pytest.approx(12.0 + 4.3027 * 2 / math.sqrt(3), abs=1e-3)
    assert row["cost"] == pytest.approx(20.0)
    assert row["cost_low"] == pytest.approx(20.0) and row["cost_high"] == pytest.approx(20.0)  # keine Streuung zwischen den Läufen
    assert {"satisfied", "satisfied_low", "satisfied_high", "budget", "episode_len"} <= set(table.columns)


def test_cell_arm_table_lists_the_rule_arms_in_order_followed_by_trained():
    table = cell_arm_table(_frame(), _rule())
    assert list(table["arm"]) == ["stay", "repel_w0", "repel_w1", "repel_w4", "repel_budget", "trained"]


# ---------------------------------------------------------------- Frontier


def _one_run(**per_arm):
    return _frame(seeds=[0], **per_arm)


def test_frontier_gain_is_zero_when_the_budget_arm_lies_on_the_fixed_line():
    # zwischen (Kosten 10, Return 7) und (20, 10) liegt bei Kosten 15 der Return 8,5
    result = frontier_gain(_one_run(), _rule())
    assert result["reason"] == "ok"
    assert result["gain"] == pytest.approx(0.0, abs=1e-9)


def test_frontier_gain_is_positive_when_the_budget_arm_lies_above_it():
    result = frontier_gain(_one_run(repel_budget=(9.5, 15.0)), _rule())
    assert result["reason"] == "ok"
    assert result["gain"] == pytest.approx(1.0)


def test_frontier_gain_reports_nan_with_reason_outside_the_cost_range():
    for cost in (25.0, 2.0):  # über dem teuersten und unter dem billigsten festen Arm
        result = frontier_gain(_one_run(repel_budget=(9.5, cost)), _rule())
        assert result["reason"] == "outside"
        assert math.isnan(result["gain"])


def test_frontier_gain_reports_nan_with_reason_too_few_points():
    # nur zwei feste Arme: keine Linie mit drei Punkten
    result = frontier_gain(_one_run(), _rule(weights=(0.0, 4.0)))
    assert result["reason"] == "too_few_points"
    assert math.isnan(result["gain"])


def test_frontier_gain_merges_ties_in_cost_and_needs_three_distinct_costs():
    # w1 und w2 mit gleichen Kosten 10: ihre Returns 7 und 9 werden zu 8 gemittelt, es bleiben drei verschiedene Kosten
    tie = frontier_gain(_one_run(repel_w2=(9.0, 10.0)), _rule(weights=(0.0, 1.0, 2.0, 4.0)))
    assert tie["reason"] == "ok"
    assert tie["gain"] == pytest.approx(8.5 - 9.0)  # Linie bei Kosten 15 zwischen (10, 8) und (20, 10) = 9,0
    # alle festen Arme mit denselben Kosten: nur ein Kostenwert
    flat = frontier_gain(_one_run(repel_w0=(10.0, 10.0), repel_w4=(3.0, 10.0)), _rule())
    assert flat["reason"] == "too_few_points" and math.isnan(flat["gain"])


def test_frontier_gain_reports_nan_with_reason_not_finite_for_a_nan_return():
    result = frontier_gain(_one_run(repel_budget=(float("nan"), 15.0)), _rule())
    assert result["reason"] == "not_finite" and math.isnan(result["gain"])


def test_frontier_gain_can_measure_another_arm_against_the_same_line():
    result = frontier_gain(_one_run(trained=(9.5, 15.0)), _rule(), arm="trained")
    assert result["reason"] == "ok" and result["gain"] == pytest.approx(1.0)


def test_frontier_gain_fails_loudly_for_a_missing_arm():
    df = _one_run()
    df = df[df["arm"] != "repel_budget"]
    with pytest.raises(ValueError, match="repel_budget"):
        frontier_gain(df, _rule())


# ---------------------------------------------------------------- Urteile


def test_v0_failure_blocks_v1_and_v2_and_reads_unusable():
    # Return der direkten Zielansteuerung (3) liegt unter der Hälfte des trainierten High-Levels (10)
    df = _frame(repel_w0=(3.0, 20.0))
    cell = verdicts(df, _rule())["B10"]
    assert cell["V0"]["passed"] is False
    assert cell["V1"] is None and cell["V2"] is None
    assert cell["reading"].startswith("unbrauchbar")


def test_v0_is_not_defined_when_the_trained_return_is_not_positive():
    cell = verdicts(_frame(trained=(-1.0, 18.0)), _rule())["B10"]
    assert cell["V0"]["passed"] is False and "nicht positiv" in cell["V0"]["note"]
    assert cell["reading"].startswith("unbrauchbar")


def test_v1_passes_with_a_clear_paired_cost_reduction():
    # Budget 10: verlangt wird eine Kostensenkung ab 2,5 und höchstens halber Return-Verlust (Return mindestens 5).
    # w1 senkt die Kosten um 10 bei Return 7: besteht. w4 senkt um 16, verliert aber Return 7 von 10: besteht nicht.
    ok = verdicts(_frame(), _rule())["B10"]["V1"]
    assert ok["passed"] is True
    by_weight = {w["weight"]: w for w in ok["weights"]}
    assert by_weight[1.0]["passed"] is True
    assert by_weight[4.0]["cost_ok"] is True and by_weight[4.0]["return_ok"] is False and by_weight[4.0]["passed"] is False


def test_v1_fails_when_the_return_loss_is_too_large():
    lossy = _frame(repel_w1=(2.0, 10.0), repel_w4=(1.0, 4.0))  # beide verlieren mehr als die Hälfte vom Return des Gewichts 0
    bad = verdicts(lossy, _rule())["B10"]["V1"]
    assert bad["passed"] is False
    assert all(w["return_ok"] is False for w in bad["weights"])


def test_v1_fails_when_the_reduction_interval_contains_zero():
    # Senkung je Lauf 0 / 6 / 3: Mittel 3 >= 2,5, aber das t-Intervall (s = 3) überdeckt die 0
    runs = [(7.0, 20.0), (7.0, 14.0), (7.0, 17.0)]
    noisy = verdicts(_frame(repel_w1=runs, repel_w4=runs), _rule())["B10"]["V1"]
    assert noisy["passed"] is False
    for row in noisy["weights"]:
        assert row["reduction_mean"] == pytest.approx(3.0)
        assert row["reduction_low"] < 0


def test_v1_pairs_the_cost_reduction_by_run():
    # Die Senkung ist in jedem Lauf fast gleich (5 / 5,5 / 5), die Kosten selbst unterscheiden sich stark zwischen den Läufen:
    # gepaart ist das Intervall schmal (Senkung klar > 0), ungepaart (Streuung ~20) wäre es das nicht.
    w0 = [(10.0, 20.0), (10.0, 40.0), (10.0, 60.0)]
    w1 = [(8.0, 15.0), (8.0, 34.5), (8.0, 55.0)]
    df = _frame(repel_w0=w0, repel_w1=w1)
    for frame in (df, df.sample(frac=1.0, random_state=3)):  # die Zeilenfolge darf keine Rolle spielen
        result = verdicts(frame, _rule())["B10"]["V1"]
        w1_row = next(w for w in result["weights"] if w["weight"] == 1.0)
        assert w1_row["reduction_mean"] == pytest.approx(5.5 / 3 + 10 / 3)
        assert w1_row["reduction_low"] > 4.0 and w1_row["passed"] is True


def test_v2_uses_the_lower_interval_bound():
    # Gewinne 1,0 / 0,0 / 2,0: Mittel 1, aber Untergrenze des Intervalls unter 0
    gains = [(9.5, 15.0), (8.5, 15.0), (10.5, 15.0)]
    weak = verdicts(_frame(repel_budget=gains), _rule())["B10"]["V2"]
    assert weak["gain_mean"] == pytest.approx(1.0) and weak["gain_low"] < 0
    assert weak["passed"] is False and weak["n_valid"] == 3 and weak["invalid"] == {}


def test_v2_counts_invalid_runs_instead_of_hiding_them():
    # klarer Gewinn in drei Läufen; ein vierter liegt außerhalb der Kostenspanne und wird gezählt
    seeds = [0, 1, 2, 3]
    strong = _frame(seeds=seeds, repel_budget=[(9.5, 15.0), (9.6, 15.0), (9.4, 15.0), (9.5, 30.0)])
    cell = verdicts(strong, _rule(seeds=seeds))["B10"]["V2"]
    assert cell["passed"] is True and cell["gain_low"] > 0
    assert cell["n_valid"] == 3 and cell["invalid"] == {"outside": 1}


def test_v2_is_undetermined_with_fewer_than_two_valid_runs():
    seeds = [0, 1]
    df = _frame(seeds=seeds, repel_budget=[(9.5, 15.0), (9.5, 30.0)])
    cell = verdicts(df, _rule(seeds=seeds))["B10"]
    assert cell["V2"]["passed"] is None and cell["V2"]["n_valid"] == 1
    assert "nicht bestimmbar" in cell["reading"]


def test_the_reading_follows_the_table_of_the_plan():
    clear_gain = _frame(repel_budget=[(9.5, 15.0), (9.6, 15.0), (9.4, 15.0)])
    assert "Spielraum für" in verdicts(clear_gain, _rule())["B10"]["reading"]
    # Gewinne -0,1 / 0 / +0,1 (Mittel 0, Intervall überdeckt die 0): kein Vorteil, ohne Abhängigkeit von exakter Gleitkomma-Null
    no_gain = verdicts(_frame(repel_budget=[(8.4, 15.0), (8.5, 15.0), (8.6, 15.0)]), _rule())["B10"]["reading"]
    assert "Ursache liegt in der Aufgabe" in no_gain
    no_control = _frame(repel_w1=(7.0, 20.0), repel_w4=(3.0, 20.0))  # kein Gewicht senkt die Kosten
    assert "steuern die Kosten" in verdicts(no_control, _rule())["B10"]["reading"]


def test_the_trained_arm_position_is_reported_without_a_verdict():
    cell = verdicts(_frame(trained=(9.5, 15.0)), _rule())["B10"]
    assert cell["trained_vs_frontier"]["gain_mean"] == pytest.approx(1.0)
    assert "passed" not in cell["trained_vs_frontier"]


def test_v0_threshold_is_the_validity_ratio_of_the_trained_return():
    assert verdicts(_frame(repel_w0=(5.01, 20.0)), _rule())["B10"]["V0"]["passed"] is True   # knapp über 0,5 * 10
    assert verdicts(_frame(repel_w0=(4.99, 20.0)), _rule())["B10"]["V0"]["passed"] is False  # knapp darunter


def test_the_required_cost_reduction_scales_with_the_budget_of_the_cell():
    # Senkung 5 durch Gewicht 1: reicht bei B10 (verlangt 2,5), nicht bei B25 (verlangt 6,25); Gewicht 4 verliert zu viel Return
    both = pd.concat([_frame(budget=10, repel_w1=(7.0, 15.0)), _frame(budget=25, repel_w1=(7.0, 15.0))], ignore_index=True)
    result = verdicts(both, _rule(budgets=(10, 25)))
    assert result["B10"]["V1"]["passed"] is True
    assert result["B25"]["V1"]["passed"] is False
    assert result["B25"]["V1"]["min_reduction"] == pytest.approx(6.25)


def test_the_frontier_is_sorted_by_cost_not_by_weight():
    # Gewicht 1 ist hier teurer als Gewicht 0: nach Kosten sortiert (4, 3), (10, 10), (20, 7); bei Kosten 15 liegt die Linie bei 8,5
    result = frontier_gain(_one_run(repel_w0=(10.0, 10.0), repel_w1=(7.0, 20.0), repel_budget=(9.0, 15.0)), _rule())
    assert result["reason"] == "ok" and result["gain"] == pytest.approx(0.5)


def test_v1_is_undetermined_with_a_single_run():
    cell = verdicts(_frame(seeds=[0]), _rule(seeds=[0]))["B10"]
    assert cell["V1"]["passed"] is None and cell["V2"] is not None
    assert "nicht bestimmbar" in cell["reading"]


def test_v2_needs_the_minimum_fraction_of_valid_runs():
    # 5 Läufe, nur 2 mit Linie (Kosten des Budget-Arms sonst außerhalb): bei Anteil 0,5 verlangt V2 mindestens 3
    seeds = [0, 1, 2, 3, 4]
    stats = [(9.5, 15.0), (9.6, 15.0), (9.5, 30.0), (9.5, 30.0), (9.5, 30.0)]
    cell = verdicts(_frame(seeds=seeds, repel_budget=stats), _rule(seeds=seeds))["B10"]["V2"]
    assert cell["n_valid"] == 2 and cell["needed_valid"] == 3 and cell["passed"] is None
    assert cell["invalid"] == {"outside": 3}


def test_a_cell_with_a_pair_missing_for_one_run_stops_instead_of_averaging_over_different_runs():
    df = _frame()
    df = df[~((df["arm"] == "repel_w1") & (df["seed"] == 1))]
    with pytest.raises(ValueError, match="Paarung"):
        verdicts(df, _rule())


def test_each_cell_gets_its_own_verdict():
    rule = _rule(budgets=(10, 25))
    good = _frame(budget=10)
    bad = _frame(budget=25, repel_w0=(3.0, 20.0))  # V0 fällt in B25 durch
    result = verdicts(pd.concat([good, bad], ignore_index=True), rule)
    assert result["B10"]["V0"]["passed"] is True and result["B25"]["V0"]["passed"] is False
    assert result["B25"]["reading"].startswith("unbrauchbar")
    assert result["B10"]["V1"] is not None


def test_a_cell_without_any_run_stops_with_a_clear_error():
    with pytest.raises(ValueError, match="B25"):
        verdicts(_frame(budget=10), _rule(budgets=(10, 25)))


# ---------------------------------------------------------------- Einlesen und Regel


def _write(out_dir: Path, df: pd.DataFrame, manifest: bool = True) -> None:
    """Lauf-Dateien wie die Laufschleife sie schreibt, dazu das Manifest der Regel `_rule()`."""
    for run, part in df.groupby("run"):
        part.to_csv(out_dir / f"controllability_{run}.csv", index=False)
    if manifest:
        write_manifest(out_dir, _rule())


def test_load_probe_reads_all_run_files(tmp_path):
    _write(tmp_path, _frame())
    df, missing = load_probe(tmp_path, _rule())
    assert missing == [] and len(df) == 3 * 6 * N_EPISODES
    assert list(df.columns) == RESULT_COLUMNS


def test_missing_runs_are_reported_not_ignored(tmp_path):
    _write(tmp_path, _frame(seeds=[0, 1]))
    with pytest.raises(FileNotFoundError, match="hiro_baseline_B10_T1000_s2"):
        load_probe(tmp_path, _rule())
    df, missing = load_probe(tmp_path, _rule(), allow_missing=True)
    assert missing == ["hiro_baseline_B10_T1000_s2"] and df["seed"].nunique() == 2


def test_load_probe_rejects_files_of_runs_the_rule_does_not_name(tmp_path):
    _write(tmp_path, _frame(seeds=[0, 1, 2, 7]))
    with pytest.raises(ValueError, match="s7"):
        load_probe(tmp_path, _rule())


def test_load_probe_rejects_an_incomplete_arm_set_or_episode_count(tmp_path):
    df = _frame()
    _write(tmp_path, df[df["arm"] != "stay"])
    with pytest.raises(ValueError, match="stay"):
        load_probe(tmp_path, _rule())
    other = tmp_path / "b"
    other.mkdir()
    _write(other, df[~((df["arm"] == "repel_w1") & (df["episode"] == 1))])
    with pytest.raises(ValueError, match="repel_w1"):
        load_probe(other, _rule())


def test_load_probe_rejects_columns_that_contradict_the_file_name(tmp_path):
    for column, value, message in (("budget", 25.0, "budget"), ("seed", 5, "seed"), ("episode_len", 500, "episode_len"),
                                   ("system", "hiro_chrl", "system")):
        folder = tmp_path / column
        folder.mkdir()
        df = _frame()
        df.loc[df["seed"] == 2, column] = value
        _write(folder, df)
        with pytest.raises(ValueError, match=message):
            load_probe(folder, _rule())


def test_load_probe_rejects_reset_seeds_that_do_not_follow_seed_base_plus_episode(tmp_path):
    df = _frame()
    df.loc[(df["seed"] == 1) & (df["arm"] == "repel_w1"), "reset_seed"] = 5
    _write(tmp_path, df)
    with pytest.raises(ValueError, match="reset_seed"):
        load_probe(tmp_path, _rule())


def test_load_probe_needs_a_manifest_that_matches_the_rule(tmp_path):
    _write(tmp_path, _frame(), manifest=False)
    with pytest.raises(ValueError, match="probe_manifest"):
        load_probe(tmp_path, _rule())
    other = tmp_path / "b"
    other.mkdir()
    _write(other, _frame())
    changed = _rule()
    changed["repulsion"]["margin"] = 0.9
    with pytest.raises(ValueError, match="passt nicht"):
        load_probe(other, changed)


def test_load_probe_rejects_missing_values(tmp_path):
    df = _frame()
    df.loc[df.index[0], "ret"] = float("nan")
    _write(tmp_path, df)
    with pytest.raises(ValueError, match="ret"):
        load_probe(tmp_path, _rule())


def test_load_probe_ignores_the_files_the_analysis_itself_writes(tmp_path):
    _write(tmp_path, _frame())
    (tmp_path / "analysis_verdicts.json").write_text("{}", encoding="utf-8")
    (tmp_path / "analysis_cell_arm_table.csv").write_text("a\n1\n", encoding="utf-8")
    df, missing = load_probe(tmp_path, _rule())
    assert missing == [] and len(df) == 3 * 6 * N_EPISODES


@pytest.mark.parametrize("change, message", [
    (lambda v: v.pop("alpha"), "alpha"),
    (lambda v: v.update(alpha=1.5), "alpha"),
    (lambda v: v.update(validity_min_return_ratio=0), "validity_min_return_ratio"),
    (lambda v: v.update(control_min_cost_reduction_frac_of_budget=-1), "control_min_cost_reduction_frac_of_budget"),
    (lambda v: v.update(control_max_return_loss_ratio=1.0), "control_max_return_loss_ratio"),
    (lambda v: v.pop("v2_min_valid_fraction"), "v2_min_valid_fraction"),
    (lambda v: v.update(v2_min_valid_fraction=0), "v2_min_valid_fraction"),
    (lambda v: v.update(v2_min_valid_fraction=1.5), "v2_min_valid_fraction"),
])
def test_validate_verdicts_rejects_unusable_values(change, message):
    rule = _rule()
    change(rule["verdicts"])
    with pytest.raises(ValueError, match=message):
        validate_verdicts(rule)


def test_validate_verdicts_needs_exactly_one_weight_zero_arm():
    rule = _rule(weights=(1.0, 4.0))
    with pytest.raises(ValueError, match="Gewicht 0"):
        validate_verdicts(rule)


def test_validate_verdicts_needs_exactly_one_system():
    rule = _rule()
    rule["systems"] = ["hiro_baseline", "hiro_chrl"]
    with pytest.raises(ValueError, match="System"):
        validate_verdicts(rule)


def test_validate_verdicts_needs_unique_budgets_per_cell():
    rule = _rule(budgets=(10, 10))
    with pytest.raises(ValueError, match="B10"):
        validate_verdicts(rule)


def test_the_committed_rule_passes_the_verdict_validation():
    import yaml
    path = Path(__file__).resolve().parents[1] / "configs" / "controllability_rule.yaml"
    validate_verdicts(yaml.safe_load(path.read_text(encoding="utf-8")))


def test_the_committed_rule_reaches_the_budget_region_and_has_one_budget_arm_with_weight_max_16():
    import yaml
    path = Path(__file__).resolve().parents[1] / "configs" / "controllability_rule.yaml"
    rule = yaml.safe_load(path.read_text(encoding="utf-8"))
    weights = {a["name"]: a["weight"] for a in rule["arms"] if a["kind"] == "repel"}
    assert weights["repel_w8"] == 8.0 and weights["repel_w16"] == 16.0
    budget_arms = [a for a in rule["arms"] if a["kind"] == "repel_budget"]
    assert [(a["name"], a["weight_max"]) for a in budget_arms] == [("repel_budget", 16.0)]


# ---------------------------------------------------------------- Bericht


def test_write_report_writes_table_and_verdicts_and_leaves_the_run_files_alone(tmp_path):
    _write(tmp_path, _frame())
    run_files = {p.name: p.read_bytes() for p in tmp_path.glob("controllability_*.csv")}
    report = tmp_path / "analysis_verdicts.json"
    text = write_report(tmp_path, _rule(), report)
    assert (tmp_path / "analysis_cell_arm_table.csv").exists() and report.exists()
    stored = json.loads(report.read_text(encoding="utf-8"))
    assert stored["verdicts"]["B10"]["V0"]["passed"] is True
    assert stored["missing_runs"] == [] and stored["partial"] is False and "limitation" in stored
    assert "B10" in text and "Einschränkung" in text
    assert "NaN" not in report.read_text(encoding="utf-8")  # NaN steht als null im JSON
    assert {p.name: p.read_bytes() for p in tmp_path.glob("controllability_*.csv")} == run_files


def test_write_report_with_missing_runs_names_them_in_the_file_and_the_text(tmp_path):
    _write(tmp_path, _frame(seeds=[0, 1]))
    report = tmp_path / "analysis_verdicts.json"
    text = write_report(tmp_path, _rule(), report, allow_missing=True)
    stored = json.loads(report.read_text(encoding="utf-8"))
    assert stored["missing_runs"] == ["hiro_baseline_B10_T1000_s2"] and stored["partial"] is True
    assert "hiro_baseline_B10_T1000_s2" in text and "ZWISCHENSTAND" in text


def test_write_report_puts_the_table_next_to_a_redirected_report(tmp_path):
    _write(tmp_path, _frame())
    target = tmp_path / "ergebnis"
    target.mkdir()
    write_report(tmp_path, _rule(), target / "urteile.json")
    assert (target / "analysis_cell_arm_table.csv").exists() and (target / "urteile.json").exists()
    assert not (tmp_path / "analysis_cell_arm_table.csv").exists()  # nichts landet im Ordner der Eingabedateien


def test_the_command_line_exits_with_code_2_when_runs_are_missing_and_writes_nothing(tmp_path):
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    _write(tmp_path, _frame(seeds=[0, 1]))
    rule_file = tmp_path / "regel.yaml"
    import yaml
    rule_file.write_text(yaml.safe_dump(_rule()), encoding="utf-8")
    done = subprocess.run([sys.executable, str(root / "scripts" / "analyze_controllability.py"), "--out-dir", str(tmp_path),
                           "--rule", str(rule_file)], capture_output=True, text=True, encoding="utf-8", env={**__import__("os").environ, "PYTHONUTF8": "1"})
    assert done.returncode == 2 and "hiro_baseline_B10_T1000_s2" in done.stderr
    assert not (tmp_path / "analysis_verdicts.json").exists()
