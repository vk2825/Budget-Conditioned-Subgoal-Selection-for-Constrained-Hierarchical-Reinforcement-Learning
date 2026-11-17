"""Auswertung des Folgeexperiments mit dem Überschreitungssignal: Kennzahl `overshoot` und Gültigkeitsbedingung.

Zahlen sind synthetisch und von Hand nachrechenbar. Die Läufe haben je 10 Episoden mit gleichen Kosten `B + extra`, ihr
`overshoot` ist also `extra`; die Grenze der Bedingung ist `tolerance * limit_frac * B` (hier 1,5 * 0,2 * B).
"""
import hashlib
import importlib.util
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

from chrl.analysis.overshoot import episode_overshoot
from chrl.analysis.sweep_tables import (CELL_COLUMNS, PAIRED_COLUMNS, RUN_COLUMNS, SCALING_COLUMNS, cell_table,
                                        constraint_settings, label_paired, label_scaling, load_sweep, paired_difference,
                                        scaling_difference, scaling_is_primary, scaling_role)
from chrl.launch.matrix import expand_matrix
from test_sweep_tables import TABLES, _sha, _summary

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "summarize_sweep.py"
COMMITTED_RULE = yaml.safe_load((REPO / "configs" / "overshoot_analysis.yaml").read_text(encoding="utf-8"))
COMMITTED_MATRIX = yaml.safe_load((REPO / "configs" / "sweep_overshoot.yaml").read_text(encoding="utf-8"))
MATRIX = {**COMMITTED_MATRIX, "seeds": COMMITTED_MATRIX["seeds"][:5]}  # 5 Seeds genügen für die Logik (min_seeds: 5)
LIMIT_FRAC, TOLERANCE = 0.2, 1.5
RULE = {**COMMITTED_RULE, "constraint": {**COMMITTED_RULE["constraint"], "limit_frac": LIMIT_FRAC}}
LIMIT = {10.0: TOLERANCE * LIMIT_FRAC * 10, 25.0: TOLERANCE * LIMIT_FRAC * 25}  # 3,0 und 7,5 je Zelle
N_EPISODES = 10
OUTPUTS = ("sweep_runs.csv", "sweep_cells.csv", "sweep_paired.csv", "sweep_scaling.csv")


# ---------- Hilfen ----------

def _write_episodes(path: Path, costs) -> None:
    lines = ["episode,reset_seed,ret,cost,length,satisfied"]
    lines += [f"{i},{1000000 + i},1.0,{cost},1000,{int(cost <= 25)}" for i, cost in enumerate(costs)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


HIRO_CONFIG = {"k": 25, "goal_scale": 0.75, "relabel_candidates": 10, "relabel_std": 0.1, "budget_floor": -1.0,
               "cost_signal": "overshoot", "overshoot_limit_frac": LIMIT_FRAC}  # wie von HiroConfig.to_dict geschrieben


def _write_run(root: Path, spec, extra: float, ret: float, hiro_config=HIRO_CONFIG) -> None:
    """Fertiger, bewerteter Lauf mit `N_EPISODES` Episoden der Kosten `budget + extra` und `hiro_config.json`
    (`hiro_config=None`: Datei weglassen)."""
    run = root / spec.run_id
    run.mkdir(parents=True, exist_ok=True)
    if hiro_config is not None:
        (run / "hiro_config.json").write_text(json.dumps(hiro_config), encoding="utf-8")
    model = f"Modell {spec.run_id}".encode("utf-8")
    (run / "model.pt").write_bytes(model)
    _write_episodes(run / "eval_episodes.csv", [spec.budget + extra] * N_EPISODES)
    decisions_name, decisions_text = TABLES["decisions"][0], TABLES["decisions"][1]
    (run / decisions_name).write_bytes(decisions_text.encode("utf-8"))
    episodes_bytes = (run / "eval_episodes.csv").read_bytes()
    content = _summary(spec.system, spec.budget, spec.episode_len, ret=ret, cost=spec.budget + extra,
                       model_sha256=_sha(model), episodes_rows=N_EPISODES, episodes_sha256=_sha(episodes_bytes),
                       decisions_sha256=_sha(decisions_text.encode("utf-8")))
    (run / "eval_summary.json").write_text(json.dumps(content), encoding="utf-8")
    (run / "summary.json").write_text(json.dumps({"total_steps": content["model_total_steps"], "algo": spec.system,
                                                  "seed": spec.seed}),
                                      encoding="utf-8")


def _ret(spec) -> float:
    """CHRL liegt je Seed 2 bis 2,4 über der Baseline: klarer Effekt für den Return."""
    return 5.0 + 0.1 * spec.seed + (2.0 + 0.1 * (spec.seed % 5) if spec.system == "chrl" else 0.0)


def _write_all(root: Path, extra=lambda spec: 1.0, ret=_ret) -> None:
    for spec in expand_matrix(MATRIX):
        _write_run(root, spec, extra(spec), ret(spec))


def _tables(root: Path, rule=RULE):
    runs = load_sweep(root, MATRIX, rule)
    cells = cell_table(runs, rule)
    paired = pd.concat([paired_difference(runs, metric, rule) for metric in rule["metrics"]], ignore_index=True)
    scaling = pd.concat([scaling_difference(runs, metric, rule) for metric in rule["metrics"]], ignore_index=True)
    return runs, cells, label_paired(paired, rule, cells), label_scaling(scaling, rule, cells)


def _met(cells: pd.DataFrame, system: str, budget: float) -> bool:
    return bool(cells[(cells["system"] == system) & (cells["budget"] == budget)]["constraint_met"].iloc[0])


def _primary(table: pd.DataFrame, **conditions) -> pd.Series:
    selected = table[table["metric"] == "ret"]
    for column, value in conditions.items():
        selected = selected[selected[column] == value]
    assert len(selected) == 1, selected
    return selected.iloc[0]


# ---------- episode_overshoot ----------

def test_episode_overshoot_hand_calculation(tmp_path):
    path = tmp_path / "eval_episodes.csv"
    _write_episodes(path, [2, 6, 10])
    assert episode_overshoot(path, 5.0) == pytest.approx(2.0)  # (0 + 1 + 5) / 3


def test_episode_overshoot_is_zero_when_no_episode_exceeds_the_budget(tmp_path):
    path = tmp_path / "eval_episodes.csv"
    _write_episodes(path, [0, 4.9, 5.0])
    assert episode_overshoot(path, 5.0) == 0.0


def test_episode_overshoot_reads_the_cost_column_by_name_not_by_position(tmp_path):
    path = tmp_path / "eval_episodes.csv"
    path.write_text("cost,ret\n9,100\n1,100\n", encoding="utf-8")
    assert episode_overshoot(path, 5.0) == pytest.approx(2.0)  # (4 + 0) / 2


@pytest.mark.parametrize("text,message", [
    ("episode,ret\n0,1.0\n", "cost"),                  # Spalte fehlt
    ("episode,cost\n", "keine Episoden"),              # leer
    ("episode,cost\n0,nan\n1,3\n", "endlich"),         # NaN
    ("episode,cost\n0,inf\n", "endlich"),              # unendlich
    ("episode,cost\n0,viel\n", "Zahl"),                # kein Zahlenwert
])
def test_episode_overshoot_rejects_unusable_episode_files(tmp_path, text, message):
    path = tmp_path / "eval_episodes.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        episode_overshoot(path, 5.0)


@pytest.mark.parametrize("budget", [math.nan, math.inf, -1.0])
def test_episode_overshoot_rejects_an_unusable_budget(tmp_path, budget):
    path = tmp_path / "eval_episodes.csv"
    _write_episodes(path, [2, 6])
    with pytest.raises(ValueError, match="budget"):
        episode_overshoot(path, budget)


def test_episode_overshoot_of_a_missing_file_is_a_file_not_found_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        episode_overshoot(tmp_path / "gibt_es_nicht.csv", 5.0)


# ---------- die festgelegten Dateien ----------

def test_committed_overshoot_rule_has_the_registered_values():
    old = yaml.safe_load((REPO / "configs" / "sweep_analysis.yaml").read_text(encoding="utf-8"))
    expected = {**old, "metrics": ["ret", "cost", "satisfaction_rate", "overshoot"], "primary_metric": "ret",
                "safety_metrics": ["cost", "satisfaction_rate", "overshoot"],
                "better": {"ret": "higher", "cost": "lower", "satisfaction_rate": "higher", "overshoot": "lower"},
                "rq1_cell": {"budget": 25, "episode_len": 1000},
                "rq2_budget_cells": [{"budget": 10, "episode_len": 1000}, {"budget": 25, "episode_len": 1000}],
                "rq2_length_cells": [],
                "scaling_pairs": [{"name": "budget_10_vs_25", "a": {"budget": 10, "episode_len": 1000},
                                   "b": {"budget": 25, "episode_len": 1000}}],
                "min_seeds": 5, "steps": 2_500_000, "k": 25, "goal_scale": 0.75, "scaling_primary": False,
                "constraint": {"metric": "overshoot", "limit_frac": 0.4, "tolerance": 1.5}}
    assert COMMITTED_RULE == expected


def test_committed_follow_up_matrix_has_the_registered_values():
    assert COMMITTED_MATRIX == {
        "systems": ["hiro_baseline", "chrl"],
        "cells": [{"budget": 10, "episode_len": 1000}, {"budget": 25, "episode_len": 1000}],
        "seeds": list(range(200, 210)), "order": "seed_major"}


def test_the_limit_fraction_of_the_committed_rule_is_the_one_chosen_by_the_pilot():
    # Vom Piloten gewählt (2026-11-11, Exit 0), in einem eigenen Commit vor jeder Auswertung echter Daten eingetragen.
    assert COMMITTED_RULE["constraint"]["limit_frac"] == 0.4


def _script_module():
    spec = importlib.util.spec_from_file_location("summarize_sweep_overshoot", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_committed_rule_and_matrix_pass_the_consistency_checks_of_the_script():
    module = _script_module()
    module._check_rule_cells(COMMITTED_RULE, COMMITTED_MATRIX)
    module._check_rule_roles(COMMITTED_RULE, COMMITTED_MATRIX)
    module._check_rule_better(COMMITTED_RULE)
    matrix_cells = {(float(c["budget"]), int(c["episode_len"])) for c in COMMITTED_MATRIX["cells"]}

    def cells(entries):
        return {(float(c["budget"]), int(c["episode_len"])) for c in entries}

    named = cells([COMMITTED_RULE["rq1_cell"]]) | cells(COMMITTED_RULE["rq2_budget_cells"]) | cells(
        COMMITTED_RULE["rq2_length_cells"])
    assert named == matrix_cells  # die Zellen der Regel decken die ganze Matrix ab


def test_using_a_rule_without_the_pilot_value_raises_a_clear_error():
    # Die Regel vor dem Eintrag des Pilotwerts (limit_frac null) bricht laut ab, kein stiller Ersatzwert.
    without_pilot = {**COMMITTED_RULE, "constraint": {**COMMITTED_RULE["constraint"], "limit_frac": None}}
    with pytest.raises(ValueError, match="limit_frac fehlt, der Pilot muss zuerst ausgewertet werden"):
        constraint_settings(without_pilot)
    with pytest.raises(ValueError, match="limit_frac fehlt"):
        cell_table(pd.DataFrame(columns=RUN_COLUMNS + ["overshoot"]), without_pilot)


def test_the_script_aborts_with_a_rule_without_the_pilot_value_and_writes_nothing(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "out"
    runs.mkdir()
    rule_without_pilot = tmp_path / "rule_without_pilot.yaml"
    rule_without_pilot.write_text(yaml.safe_dump({**COMMITTED_RULE, "constraint": {**COMMITTED_RULE["constraint"], "limit_frac": None}}),
                                  encoding="utf-8")
    command = [sys.executable, str(SCRIPT), "--runs-dir", str(runs), "--out-dir", str(out),
               "--matrix", str(REPO / "configs" / "sweep_overshoot.yaml"),
               "--rule", str(rule_without_pilot)]
    process = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                             env={**os.environ, "PYTHONUTF8": "1"})
    assert process.returncode == 2 and "limit_frac fehlt" in process.stderr and "Läufe:" not in process.stdout
    assert not any((out / name).exists() for name in OUTPUTS)


# ---------- Block constraint der Regel ----------

def test_constraint_settings_without_a_block_is_none():
    assert constraint_settings({k: v for k, v in RULE.items() if k != "constraint"}) is None


def test_constraint_settings_returns_the_validated_values():
    assert constraint_settings(RULE) == {"metric": "overshoot", "limit_frac": LIMIT_FRAC, "tolerance": TOLERANCE}


@pytest.mark.parametrize("block,message", [
    ({"metric": "overshoot", "tolerance": 1.5}, "limit_frac fehlt"),                      # Schlüssel fehlt
    ({"metric": "overshoot", "limit_frac": None, "tolerance": 1.5}, "limit_frac fehlt"),  # Platzhalter
    ({"metric": "overshoot", "limit_frac": 0, "tolerance": 1.5}, "limit_frac"),
    ({"metric": "overshoot", "limit_frac": -0.1, "tolerance": 1.5}, "limit_frac"),
    ({"metric": "overshoot", "limit_frac": math.inf, "tolerance": 1.5}, "limit_frac"),
    ({"metric": "overshoot", "limit_frac": math.nan, "tolerance": 1.5}, "limit_frac"),
    ({"metric": "overshoot", "limit_frac": "0.2", "tolerance": 1.5}, "limit_frac"),
    ({"metric": "overshoot", "limit_frac": True, "tolerance": 1.5}, "limit_frac"),
    ({"metric": "overshoot", "limit_frac": 0.2, "tolerance": 0}, "tolerance"),
    ({"metric": "overshoot", "limit_frac": 0.2, "tolerance": -1.5}, "tolerance"),
    ({"metric": "overshoot", "limit_frac": 0.2, "tolerance": math.nan}, "tolerance"),
    ({"metric": "overshoot", "limit_frac": 0.2}, "tolerance"),
    ({"metric": "cost2", "limit_frac": 0.2, "tolerance": 1.5}, "metric"),                 # steht nicht in metrics
    ({"limit_frac": 0.2, "tolerance": 1.5}, "metric"),
])
def test_constraint_settings_rejects_a_wrong_block(block, message):
    with pytest.raises(ValueError, match=message):
        constraint_settings({**RULE, "constraint": block})


def test_constraint_settings_rejects_a_block_that_is_not_a_mapping():
    with pytest.raises(ValueError, match="constraint"):
        constraint_settings({**RULE, "constraint": [0.2]})


# ---------- Kennzahl und Bedingung in den Tabellen ----------

def test_the_overshoot_column_is_only_added_when_the_rule_lists_the_metric(tmp_path):
    _write_all(tmp_path, extra=lambda spec: 2.0)
    runs = load_sweep(tmp_path, MATRIX, RULE)
    assert list(runs.columns) == RUN_COLUMNS + ["overshoot"]
    assert (runs["status"] == "ok").all() and np.allclose(runs["overshoot"], 2.0)
    old = {**RULE, "metrics": ["ret", "cost", "satisfaction_rate"]}
    old.pop("constraint")
    assert list(load_sweep(tmp_path, MATRIX, old).columns) == RUN_COLUMNS


def test_overshoot_is_taken_from_the_episodes_of_each_run_with_the_budget_of_its_cell(tmp_path):
    _write_all(tmp_path, extra=lambda spec: spec.budget / 10)  # B=10: 1,0; B=25: 2,5
    runs = load_sweep(tmp_path, MATRIX, RULE)
    assert np.allclose(runs["overshoot"], runs["budget"] / 10)


def test_a_run_without_a_usable_cost_column_in_its_episodes_is_corrupt_with_nan_metrics(tmp_path):
    _write_all(tmp_path)
    spec = expand_matrix(MATRIX)[0]
    path = tmp_path / spec.run_id / "eval_episodes.csv"
    path.write_text("episode,ret\n" + "\n".join(f"{i},1.0" for i in range(N_EPISODES)) + "\n", encoding="utf-8")
    summary = tmp_path / spec.run_id / "eval_summary.json"
    content = json.loads(summary.read_text(encoding="utf-8"))
    content["episodes_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()  # Tabelle ist "echt", nur ohne Kosten
    summary.write_text(json.dumps(content), encoding="utf-8")
    row = load_sweep(tmp_path, MATRIX, RULE).iloc[0]
    assert row["status"] == "corrupt" and "cost" in row["reason"]
    assert math.isnan(row["overshoot"]) and math.isnan(row["ret"])


def test_a_changed_episodes_file_is_still_caught_before_the_overshoot_is_read(tmp_path):
    _write_all(tmp_path)
    spec = expand_matrix(MATRIX)[0]
    _write_episodes(tmp_path / spec.run_id / "eval_episodes.csv", [100.0] * N_EPISODES)  # SHA-256 passt nicht mehr
    row = load_sweep(tmp_path, MATRIX, RULE).iloc[0]
    assert row["status"] == "corrupt" and "SHA-256" in row["reason"] and math.isnan(row["overshoot"])


def test_cell_table_adds_constraint_met_per_system_and_cell_and_repeats_it_on_every_metric_row(tmp_path):
    _write_all(tmp_path, extra=lambda spec: 5.0)  # B=25: 5,0 <= 7,5 erfüllt; B=10: 5,0 > 3,0 verfehlt
    _, cells, _, _ = _tables(tmp_path)
    assert list(cells.columns) == CELL_COLUMNS + ["constraint_met"]
    assert set(cells["metric"]) == {"ret", "cost", "satisfaction_rate", "overshoot"}
    assert cells.loc[cells["budget"] == 25.0, "constraint_met"].all()
    assert not cells.loc[cells["budget"] == 10.0, "constraint_met"].any()
    assert cells["constraint_met"].dtype == bool


def test_the_boundary_counts_as_met(tmp_path):
    _write_all(tmp_path, extra=lambda spec: LIMIT[spec.budget])  # genau tolerance * limit_frac * B
    _, cells, _, _ = _tables(tmp_path)
    assert cells["constraint_met"].all()


def test_just_above_the_boundary_is_not_met(tmp_path):
    _write_all(tmp_path, extra=lambda spec: LIMIT[spec.budget] + 0.01)
    _, cells, _, _ = _tables(tmp_path)
    assert not cells["constraint_met"].any()


def test_the_condition_uses_the_mean_over_the_valid_seeds(tmp_path):
    # Ein Seed weit über der Grenze, vier darunter: das Mittel entscheidet (4 * 0 + 40) / 5 = 8,0 > 7,5
    _write_all(tmp_path, extra=lambda spec: 40.0 if (spec.seed == 200 and spec.system == "chrl") else 0.0)
    _, cells, _, _ = _tables(tmp_path)
    assert not _met(cells, "chrl", 25.0) and _met(cells, "hiro_baseline", 25.0)
    assert cells[(cells["system"] == "chrl") & (cells["budget"] == 25.0) & (cells["metric"] == "overshoot")]["mean"].iloc[0] == 8.0


def test_a_cell_without_a_valid_seed_does_not_meet_the_condition(tmp_path):
    skip = {s.run_id for s in expand_matrix(MATRIX) if s.system == "chrl" and s.budget == 25.0}
    for spec in expand_matrix(MATRIX):
        if spec.run_id not in skip:
            _write_run(tmp_path, spec, 0.0, _ret(spec))
    _, cells, _, _ = _tables(tmp_path)
    assert not _met(cells, "chrl", 25.0) and _met(cells, "chrl", 10.0) and _met(cells, "hiro_baseline", 25.0)


def test_constraint_not_met_marks_paired_not_comparable(tmp_path):
    # Baseline hält die Grenze ein (1,0), CHRL in B=25 nicht (10,0 > 7,5)
    _write_all(tmp_path, extra=lambda spec: 10.0 if (spec.system == "chrl" and spec.budget == 25.0) else 1.0)
    _, cells, paired, scaling = _tables(tmp_path)
    assert _met(cells, "hiro_baseline", 25.0) and not _met(cells, "chrl", 25.0)
    primary = _primary(paired, budget=25.0)
    assert primary["reading"] == "nicht vergleichbar" and primary["role"] == "primär"
    assert primary["effect"]  # `effect` bleibt die reine Statistik (der Effekt wäre da) ...
    assert not primary["comparable"]  # ... und `comparable` ist das Tor
    # die Zelle B=10 ist in Ordnung (beide 1,0 <= 3,0), ihre Zeile bleibt lesbar
    assert _primary(paired, budget=10.0)["reading"] == "CHRL besser als Baseline"
    # die Skalierungszeile für den Return enthält die Zelle B=25: ebenfalls nicht vergleichbar
    assert _primary(scaling)["reading"] == "nicht vergleichbar" and not _primary(scaling)["comparable"]
    assert _primary(paired, budget=10.0)["comparable"]  # nur die gesperrten Zeilen sind False
    assert paired[paired["metric"] != "ret"]["comparable"].all() and scaling[scaling["metric"] != "ret"]["comparable"].all()
    assert _primary(scaling)["role"] == "beschreibend"  # scaling_primary: false in der Regel
    # Kennzahlen, die nicht primary_metric sind, behalten ihre Deutung
    others = paired[paired["metric"] != "ret"]
    assert not (others["reading"] == "nicht vergleichbar").any()
    assert not (scaling[scaling["metric"] != "ret"]["reading"] == "nicht vergleichbar").any()


def test_a_baseline_that_misses_the_condition_also_marks_the_row_not_comparable(tmp_path):
    _write_all(tmp_path, extra=lambda spec: 10.0 if (spec.system == "hiro_baseline" and spec.budget == 25.0) else 1.0)
    _, cells, paired, _ = _tables(tmp_path)
    assert not _met(cells, "hiro_baseline", 25.0)
    assert _primary(paired, budget=25.0)["reading"] == "nicht vergleichbar"


def test_a_miss_in_the_other_cell_marks_the_scaling_row_but_not_the_rq1_row(tmp_path):
    _write_all(tmp_path, extra=lambda spec: 10.0 if (spec.system == "chrl" and spec.budget == 10.0) else 1.0)
    _, cells, paired, scaling = _tables(tmp_path)
    assert not _met(cells, "chrl", 10.0) and _met(cells, "chrl", 25.0)
    assert _primary(paired, budget=25.0)["reading"] == "CHRL besser als Baseline"
    assert _primary(paired, budget=10.0)["reading"] == "nicht vergleichbar"
    assert _primary(scaling)["reading"] == "nicht vergleichbar"  # jede der vier System/Zellen-Kombinationen zählt


def test_constraint_met_marks_ok(tmp_path):
    _write_all(tmp_path, extra=lambda spec: 1.0)
    _, cells, paired, scaling = _tables(tmp_path)
    assert cells["constraint_met"].all()
    assert _primary(paired, budget=25.0)["reading"] == "CHRL besser als Baseline"
    assert not (paired["reading"] == "nicht vergleichbar").any() and not (scaling["reading"] == "nicht vergleichbar").any()


def test_the_numbers_of_the_paired_table_do_not_depend_on_the_condition(tmp_path):
    _write_all(tmp_path, extra=lambda spec: 10.0 if spec.system == "chrl" else 1.0)
    runs, cells, paired, scaling = _tables(tmp_path)
    plain = pd.concat([paired_difference(runs, metric, RULE) for metric in RULE["metrics"]], ignore_index=True)
    assert list(paired.columns) == PAIRED_COLUMNS + ["role", "reading", "comparable"]
    assert paired[PAIRED_COLUMNS].equals(plain)
    assert list(scaling.columns) == SCALING_COLUMNS + ["role", "reading", "comparable"]


def test_labelling_with_a_constraint_but_without_the_cell_table_is_an_error(tmp_path):
    _write_all(tmp_path)
    runs = load_sweep(tmp_path, MATRIX, RULE)
    paired = paired_difference(runs, "ret", RULE)
    with pytest.raises(ValueError, match="constraint_met"):
        label_paired(paired, RULE)
    with pytest.raises(ValueError, match="constraint_met"):
        label_scaling(scaling_difference(runs, "ret", RULE), RULE)


# ---------- Skript ----------

def _run_script(tmp_path, runs_dir, rule, matrix_content=None):
    out = tmp_path / "out"
    matrix, rule_file = tmp_path / "matrix.yaml", tmp_path / "rule.yaml"
    matrix.write_text(yaml.safe_dump(matrix_content or MATRIX), encoding="utf-8")
    rule_file.write_text(yaml.safe_dump(rule), encoding="utf-8")
    command = [sys.executable, str(SCRIPT), "--runs-dir", str(runs_dir), "--out-dir", str(out), "--matrix", str(matrix),
               "--rule", str(rule_file)]
    process = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                             env={**os.environ, "PYTHONUTF8": "1"})
    return process, out


def test_the_script_writes_the_overshoot_columns_and_prints_the_condition(tmp_path):
    runs = tmp_path / "runs"
    _write_all(runs, extra=lambda spec: 10.0 if (spec.system == "chrl" and spec.budget == 25.0) else 1.0)
    process, out = _run_script(tmp_path, runs, RULE)
    assert process.returncode == 0, process.stdout + process.stderr
    assert list(pd.read_csv(out / "sweep_runs.csv").columns) == RUN_COLUMNS + ["overshoot"]
    cells = pd.read_csv(out / "sweep_cells.csv")
    assert list(cells.columns) == CELL_COLUMNS + ["constraint_met"]
    paired = pd.read_csv(out / "sweep_paired.csv")
    assert list(paired.columns) == PAIRED_COLUMNS + ["role", "reading", "comparable", "n_expected_pairs", "complete"]
    assert paired[(paired["metric"] == "ret") & (paired["budget"] == 25.0)]["reading"].iloc[0] == "nicht vergleichbar"
    scaling = pd.read_csv(out / "sweep_scaling.csv")
    assert scaling[scaling["metric"] == "ret"]["reading"].iloc[0] == "nicht vergleichbar"
    assert "Bedingung" in process.stdout and "verfehlt" in process.stdout and "erfüllt" in process.stdout
    assert "overshoot (Begleiter)" in process.stdout
    assert "Deutung: nicht vergleichbar" in process.stdout
    assert not paired[(paired["metric"] == "ret") & (paired["budget"] == 25.0)]["comparable"].iloc[0]
    assert scaling["comparable"].tolist() == [False, True, True, True]
    assert not scaling["primary"].any() and scaling["role"].tolist()[0] == "beschreibend"
    lines = [line.strip() for line in process.stdout.splitlines()]
    ret_line = next(line for line in lines if line.startswith("ret (primär)"))
    assert "Effekt: nicht bewertet (Bedingung verfehlt)" in ret_line
    assert "Effekt: ja" not in ret_line and "Effekt: nein" not in ret_line
    scaling_line = next(line for line in lines if line.startswith("budget_10_vs_25 ret"))
    assert "(beschreibend)" in scaling_line and "(primär)" not in scaling_line
    assert "Effekt: nicht bewertet (Bedingung verfehlt)" in scaling_line
    cost_line = next(line for line in lines if line.startswith("cost (Begleiter)"))
    assert "nicht bewertet" not in cost_line  # Begleiter sind nicht gesperrt


def test_the_script_aborts_before_writing_when_the_limit_fraction_is_missing(tmp_path):
    runs = tmp_path / "runs"
    _write_all(runs)
    rule = {**RULE, "constraint": {**RULE["constraint"], "limit_frac": None}}
    process, out = _run_script(tmp_path, runs, rule)
    assert process.returncode == 2 and "limit_frac fehlt" in process.stderr and "Läufe:" not in process.stdout
    assert not any((out / name).exists() for name in OUTPUTS)


# ---------- unvollständige Zeilen behalten ihre Lesart, Richtung der Bedingungskennzahl ----------

def test_incomplete_rows_keep_their_reading_but_the_gate_still_closes(tmp_path):
    # CHRL in B=25 hält die Grenze nicht ein; nur 2 Seeds haben ein CHRL-Paar, verlangt sind 5
    for spec in expand_matrix(MATRIX):
        if spec.system == "chrl" and spec.budget == 25.0 and spec.seed not in (200, 201):
            continue
        _write_run(tmp_path, spec, 10.0 if (spec.system == "chrl" and spec.budget == 25.0) else 1.0, _ret(spec))
    _, cells, paired, scaling = _tables(tmp_path)
    assert not _met(cells, "chrl", 25.0)
    row = _primary(paired, budget=25.0)
    assert row["reading"] == "unvollständig (2 Paare, verlangt 5): keine Aussage" and not row["comparable"]
    assert "unvollständig" in _primary(scaling)["reading"] or _primary(scaling)["reading"] == "keine Paare"
    assert not _primary(scaling)["comparable"]


def test_a_cell_without_pairs_reads_no_pairs_not_not_comparable(tmp_path):
    skip = {s.run_id for s in expand_matrix(MATRIX) if s.system == "chrl" and s.budget == 25.0}
    for spec in expand_matrix(MATRIX):
        if spec.run_id not in skip:
            _write_run(tmp_path, spec, 0.0, _ret(spec))
    _, _, paired, _ = _tables(tmp_path)
    row = _primary(paired, budget=25.0)
    assert row["reading"] == "keine Paare" and not row["comparable"]


@pytest.mark.parametrize("better", [
    {"ret": "higher", "cost": "lower", "satisfaction_rate": "higher", "overshoot": "higher"},
    {"ret": "higher", "cost": "lower", "satisfaction_rate": "higher"},
    None,
])
def test_constraint_settings_requires_a_metric_where_lower_is_better(better):
    rule = {key: value for key, value in RULE.items() if key != "better"}
    if better is not None:
        rule["better"] = better
    with pytest.raises(ValueError, match="lower"):
        constraint_settings(rule)


# ---------- scaling_primary ----------

def test_scaling_role_is_descriptive_only_with_scaling_primary_false():
    assert scaling_role("ret", RULE) == "beschreibend"
    assert scaling_role("cost", RULE) == "Begleiter"
    assert scaling_role("ret", {**RULE, "scaling_primary": True}) == "primär"
    assert scaling_role("ret", {k: v for k, v in RULE.items() if k != "scaling_primary"}) == "primär"  # Standard


@pytest.mark.parametrize("value", ["false", 0, 1, None, [False]])
def test_scaling_primary_must_be_a_bool(value):
    with pytest.raises(ValueError, match="scaling_primary"):
        scaling_is_primary({**RULE, "scaling_primary": value})
    with pytest.raises(ValueError, match="scaling_primary"):
        scaling_role("ret", {**RULE, "scaling_primary": value})


def test_the_script_aborts_when_scaling_primary_is_not_a_bool(tmp_path):
    runs = tmp_path / "runs"
    _write_all(runs)
    process, out = _run_script(tmp_path, runs, {**RULE, "scaling_primary": "nein"})
    assert process.returncode == 2 and "scaling_primary" in process.stderr and "Läufe:" not in process.stdout
    assert not any((out / name).exists() for name in OUTPUTS)


def test_an_incomplete_scaling_row_changes_the_exit_code_by_default_but_not_with_scaling_primary_false(
        tmp_path, monkeypatch):
    """Je System und Zelle 5 gültige Seeds und je Zelle 5 Paare, aber die Seeds der vier Kombinationen überschneiden sich
    nicht: nur die Skalierungszeile hat keine Paare. Fehlende Läufe zählt schon der Lauf-Status; darum liefert eine
    nachgestellte Tabelle alle vorhandenen Zeilen mit Status ok und lässt nur einzelne Seeds weg."""
    module = _script_module()
    drop = {("hiro_baseline", 10.0): range(200, 205), ("chrl", 25.0): range(205, 210)}
    rows = [{"run_id": spec.run_id, "system": spec.system, "budget": spec.budget, "episode_len": spec.episode_len,
             "seed": spec.seed, "status": "ok", "reason": "", "ret": 5.0 + 0.1 * spec.seed + (spec.system == "chrl"),
             "cost": 20.0, "satisfaction_rate": 0.5, "overshoot": 1.0}
            for spec in expand_matrix(COMMITTED_MATRIX) if spec.seed not in drop.get((spec.system, spec.budget), ())]
    monkeypatch.setattr(module, "load_sweep", lambda runs_dir, matrix, rule: pd.DataFrame(rows, columns=RUN_COLUMNS + ["overshoot"]))
    matrix_file, rule_file = tmp_path / "matrix.yaml", tmp_path / "rule.yaml"
    matrix_file.write_text(yaml.safe_dump(COMMITTED_MATRIX), encoding="utf-8")
    (tmp_path / "runs").mkdir()

    def args(rule):
        rule_file.write_text(yaml.safe_dump(rule), encoding="utf-8")
        return type("Args", (), {"runs_dir": tmp_path / "runs", "matrix": matrix_file, "rule": rule_file,
                                 "out_dir": tmp_path / "out", "allow_incomplete": False})()

    default_rule = {key: value for key, value in RULE.items() if key != "scaling_primary"}
    assert module.summarize(args(default_rule)) == 1
    scaling = pd.read_csv(tmp_path / "out" / "sweep_scaling.csv")
    assert scaling.loc[scaling["metric"] == "ret", "n_pairs"].iloc[0] == 0 and scaling["primary"].iloc[0]
    assert not pd.read_csv(tmp_path / "out" / "sweep_cells.csv")["incomplete"].any()  # sonst wäre der Test wertlos
    assert not pd.read_csv(tmp_path / "out" / "sweep_paired.csv")["incomplete"].any()
    assert module.summarize(args({**RULE, "scaling_primary": False})) == 0
    scaling = pd.read_csv(tmp_path / "out" / "sweep_scaling.csv")
    assert scaling.loc[scaling["metric"] == "ret", "role"].iloc[0] == "beschreibend" and not scaling["primary"].any()


# ---------- Trainingssignal der Läufe (hiro_config.json) ----------

def _first_chrl_spec():
    return next(spec for spec in expand_matrix(MATRIX) if spec.system == "chrl")


def _with_config(tmp_path, config, spec=None):
    """Alle Läufe mit dem richtigen Signal, ein Lauf (`spec`, Standard: der erste CHRL-Lauf) mit `config`."""
    spec = spec or _first_chrl_spec()
    for other in expand_matrix(MATRIX):
        _write_run(tmp_path, other, 1.0, _ret(other), hiro_config=config if other.run_id == spec.run_id else HIRO_CONFIG)
    return load_sweep(tmp_path, MATRIX, RULE).set_index("run_id").loc[spec.run_id]


def test_runs_with_the_registered_signal_and_limit_are_ok(tmp_path):
    _write_all(tmp_path)
    assert (load_sweep(tmp_path, MATRIX, RULE)["status"] == "ok").all()


def test_a_run_in_expected_mode_is_a_mismatch(tmp_path):
    config = {key: value for key, value in HIRO_CONFIG.items() if key not in ("cost_signal", "overshoot_limit_frac")}
    row = _with_config(tmp_path, config)  # HiroConfig.to_dict lässt die Standardwerte weg
    assert row["status"] == "mismatch" and "cost_signal" in row["reason"] and "expected" in row["reason"]
    assert math.isnan(row["ret"]) and math.isnan(row["overshoot"])


def test_a_run_with_another_limit_fraction_is_a_mismatch(tmp_path):
    row = _with_config(tmp_path, {**HIRO_CONFIG, "overshoot_limit_frac": 0.4})
    assert row["status"] == "mismatch" and "overshoot_limit_frac" in row["reason"] and "0.4" in row["reason"]
    assert "0.2" in row["reason"]


def test_a_limit_fraction_that_differs_only_by_rounding_is_accepted(tmp_path):
    row = _with_config(tmp_path, {**HIRO_CONFIG, "overshoot_limit_frac": LIMIT_FRAC * (1 + 1e-12)})
    assert row["status"] == "ok"


@pytest.mark.parametrize("config", [{**HIRO_CONFIG, "cost_signal": "expected"},
                                    {**HIRO_CONFIG, "overshoot_limit_frac": None},
                                    {**HIRO_CONFIG, "overshoot_limit_frac": "0.2"},
                                    {**HIRO_CONFIG, "overshoot_limit_frac": True}])
def test_other_wrong_signal_values_are_mismatches(tmp_path, config):
    assert _with_config(tmp_path, config)["status"] == "mismatch"


def test_a_missing_hiro_config_is_not_ok_and_says_why(tmp_path):
    row = _with_config(tmp_path, None)
    assert row["status"] == "corrupt" and "hiro_config.json fehlt" in row["reason"] and math.isnan(row["ret"])


@pytest.mark.parametrize("damage", ["{kaputt", "[1, 2]"])
def test_an_unusable_hiro_config_is_corrupt(tmp_path, damage):
    spec = _first_chrl_spec()
    _with_config(tmp_path, HIRO_CONFIG, spec)
    (tmp_path / spec.run_id / "hiro_config.json").write_text(damage, encoding="utf-8")
    row = load_sweep(tmp_path, MATRIX, RULE).set_index("run_id").loc[spec.run_id]
    assert row["status"] == "corrupt" and "hiro_config.json" in row["reason"]


def test_a_wrong_signal_is_reported_by_the_script_and_exit_code_is_one(tmp_path):
    runs = tmp_path / "runs"
    for spec in expand_matrix(MATRIX):
        _write_run(runs, spec, 1.0, _ret(spec), hiro_config={**HIRO_CONFIG, "cost_signal": "expected"}
                   if spec.run_id == _first_chrl_spec().run_id else HIRO_CONFIG)
    process, out = _run_script(tmp_path, runs, RULE)
    assert process.returncode == 1 and "mismatch 1" in process.stdout and "cost_signal" in process.stdout


def test_without_the_constraint_block_hiro_config_is_not_read(tmp_path):
    old = {key: value for key, value in RULE.items() if key != "constraint"}
    for spec in expand_matrix(MATRIX):
        _write_run(tmp_path, spec, 1.0, _ret(spec), hiro_config=None)  # keine Datei: die alte Regel liest sie nicht
    assert (load_sweep(tmp_path, MATRIX, old)["status"] == "ok").all()


# ---------- dokumentierter Startbefehl ----------

def test_the_documented_launch_command_of_the_main_run_names_the_registered_settings():
    text = (REPO / "configs" / "sweep_overshoot.yaml").read_text(encoding="utf-8")
    header = " ".join(line.lstrip("# ").strip() for line in text.splitlines() if line.startswith("#"))
    for part in ("--steps 2500000", "--hiro-config configs/hiro_k25.yaml", "--hiro-set budget_floor=-1",
                 "--hiro-set cost_signal=overshoot", "--hiro-set overshoot_limit_frac=<f>",
                 "--config configs/sweep_overshoot.yaml", "--runs-dir runs/overshoot_main", "--max-parallel 10"):
        assert part in header, part
    assert COMMITTED_RULE["steps"] == 2_500_000  # die Auswertung verlangt dieselbe Schrittzahl


@pytest.mark.parametrize("name", ["sweep_overshoot_pilot.yaml", "overshoot_pilot_rule.yaml"])
def test_the_documented_launch_command_of_the_pilot_names_the_steps_explicitly(name):
    text = (REPO / "configs" / name).read_text(encoding="utf-8")
    pilot_rule = yaml.safe_load((REPO / "configs" / "overshoot_pilot_rule.yaml").read_text(encoding="utf-8"))
    assert f"--steps {pilot_rule['steps']}" in text and "--hiro-config configs/hiro_k25.yaml" in text
