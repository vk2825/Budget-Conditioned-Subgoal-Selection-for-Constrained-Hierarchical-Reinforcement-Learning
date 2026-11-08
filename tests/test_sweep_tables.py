import hashlib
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

from scipy.stats import t as student_t

from chrl.analysis.metrics import bootstrap_ci
from chrl.analysis.sweep_tables import (PAIRED_COLUMNS, SCALING_COLUMNS, add_completeness, cell_table, effect_sizes,
                                        label_paired, label_scaling, load_sweep, paired_difference, paired_role, reading,
                                        scaling_difference, scaling_role)
from chrl.launch.matrix import expand_matrix

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "summarize_sweep.py"
COMMITTED_MATRIX = yaml.safe_load((REPO / "configs" / "sweep.yaml").read_text(encoding="utf-8"))
# Die Tests legen für jeden Lauf Dateien an; mit allen 20 Seeds (200 Läufe) dauern sie Stunden. Zellen und Systeme sind die des Sweeps,
# Seeds 0 bis 9 genügen für die Logik (die vollständige Matrix prüft tests/test_matrix.py).
MATRIX = {**COMMITTED_MATRIX, "seeds": COMMITTED_MATRIX["seeds"][:10]}
COMMITTED_RULE = yaml.safe_load((REPO / "configs" / "sweep_analysis.yaml").read_text(encoding="utf-8"))
RULE = {**COMMITTED_RULE, "steps": None}  # die synthetischen Testläufe haben 1000 Schritte, die Regel nennt die des Sweeps
CELL = (25.0, 1000)
SWEEP_STEPS = COMMITTED_RULE["steps"]  # Schrittzahl der synthetischen Läufe = die der festgelegten Regel
N_RUNS = len(expand_matrix(MATRIX))  # 2 Systeme x 5 Zellen x 10 Seeds (Testmatrix)


# ---------- Hilfen ----------

NEW_KEYS = ["eval_version", "config_hash", "hiro_config_hash", "git_commit", "git_dirty", "algo", "episodes_rows",
            "decisions_rows", "episodes_sha256", "decisions_sha256"]
# Tabellen wie von pandas unter Windows geschrieben (CRLF), mit bekannter Zahl der Datenzeilen
TABLES = {"episodes": ("eval_episodes.csv", "episode,ret,cost\r\n0,1.5,2.0\r\n1,3.0,4.0\r\n"),
          "decisions": ("eval_decisions.csv", "episode,decision,b_frac\r\n0,0,1.0\r\n0,1,0.5\r\n1,0,1.0\r\n")}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _summary(system="hiro_baseline", budget=25.0, episode_len=1000, ret=5.0, cost=20.0, sat=0.5, **over):
    return {"mean_return": ret, "mean_cost": cost, "satisfaction_rate": sat, "n_episodes": 100, "seed_base": 1_000_000,
            "k": 25, "goal_scale": 0.75, "use_budget": system == "chrl", "model_total_steps": SWEEP_STEPS, "model_sha256": "ab",
            "episode_len": episode_len, "budget": budget, "env_id": "SafetyPointGoal1-v0", "eval_version": 1,
            "config_hash": "c0ffee", "hiro_config_hash": "beef01", "git_commit": "0123abc", "git_dirty": False,
            "algo": system, "episodes_rows": 2, "decisions_rows": 3, "episodes_sha256": "", "decisions_sha256": "", **over}


def _write_run(root: Path, spec, train=None, **over):
    """Fertiger, bewerteter Lauf wie von scripts/train_hiro.py und chrl.eval.run geschrieben: `model.pt`, `summary.json`,
    beide Tabellen und `eval_summary.json` mit echten SHA-256. `over` ändert die Bewertung, `train` die summary.json."""
    run = root / spec.run_id
    run.mkdir(parents=True, exist_ok=True)
    model = f"Modell {spec.run_id}".encode("utf-8")
    (run / "model.pt").write_bytes(model)
    hashes = {"model_sha256": _sha(model)}
    for prefix, (name, text) in TABLES.items():
        (run / name).write_bytes(text.encode("utf-8"))
        hashes[f"{prefix}_sha256"] = _sha(text.encode("utf-8"))  # Zeilenzahlen 2 und 3 stehen fest in _summary
    content = _summary(spec.system, spec.budget, spec.episode_len, **{**hashes, **over})
    (run / "eval_summary.json").write_text(json.dumps(content), encoding="utf-8")
    train_summary = {"total_steps": content["model_total_steps"], "algo": spec.system, "seed": spec.seed, **(train or {})}
    (run / "summary.json").write_text(json.dumps(train_summary), encoding="utf-8")


def _write_all(root: Path, value=lambda spec: {}, skip=(), train=lambda spec: {}):
    """Alle Läufe der Matrix (N_RUNS); `value(spec)` liefert Überschreibungen der Bewertung, `train(spec)` der summary.json,
    `skip` sind run_ids ohne Ordner."""
    for spec in expand_matrix(MATRIX):
        if spec.run_id not in skip:
            _write_run(root, spec, train(spec), **value(spec))


def _edit_summary(root: Path, spec, **values):
    path = root / spec.run_id / "eval_summary.json"
    content = json.loads(path.read_text(encoding="utf-8"))
    content.update(values)
    path.write_text(json.dumps(content), encoding="utf-8")


def _row(df, spec):
    return df[df["run_id"] == spec.run_id].iloc[0]


def _frame(rows):
    """Tabelle im Format von load_sweep: Zeilen (system, budget, episode_len, seed, status, ret)."""
    return pd.DataFrame([{
        "run_id": f"{s}_B{b:g}_T{t}_s{seed}", "system": s, "budget": float(b), "episode_len": t, "seed": seed,
        "status": status, "reason": "" if status == "ok" else "x", "ret": ret if status == "ok" else np.nan,
        "cost": ret * 2 if status == "ok" else np.nan, "satisfaction_rate": 0.5 if status == "ok" else np.nan,
    } for s, b, t, seed, status, ret in rows])


def _cell_rows(base, chrl, statuses_base=None, statuses_chrl=None, cell=CELL):
    rows = []
    for system, values, statuses in (("hiro_baseline", base, statuses_base), ("chrl", chrl, statuses_chrl)):
        for seed, value in enumerate(values):
            rows.append((system, cell[0], cell[1], seed, (statuses or ["ok"] * len(values))[seed], value))
    return rows


def _only(table, **conditions):
    selected = table
    for column, value in conditions.items():
        selected = selected[selected[column] == value]
    assert len(selected) == 1, selected
    return selected.iloc[0]


# ---------- Regeldatei ----------

def test_committed_rule_has_the_registered_values():
    assert COMMITTED_RULE == {
        "metrics": ["ret", "cost", "satisfaction_rate"], "alpha": 0.05, "n_boot": 10000, "bootstrap_seed": 0,
        "min_seeds": 5, "effect_interval": "t", "n_episodes": 100, "seed_base": 1_000_000, "steps": 2_500_000,
        "eval_version": 1, "k": 25, "goal_scale": 0.75, "env_id": "SafetyPointGoal1-v0",
        "primary_metric": "ret", "safety_metrics": ["cost", "satisfaction_rate"],
        "better": {"ret": "higher", "cost": "lower", "satisfaction_rate": "higher"},
        "scaling_pairs": [
            {"name": "budget_10_vs_50", "a": {"budget": 10, "episode_len": 1000}, "b": {"budget": 50, "episode_len": 1000}},
            {"name": "length_500_vs_2000", "a": {"budget": 25, "episode_len": 500},
             "b": {"budget": 25, "episode_len": 2000}}],
        "rq1_cell": {"budget": 25, "episode_len": 1000},
        "rq2_budget_cells": [{"budget": 10, "episode_len": 1000}, {"budget": 25, "episode_len": 1000},
                             {"budget": 50, "episode_len": 1000}],
        "rq2_length_cells": [{"budget": 25, "episode_len": 500}, {"budget": 25, "episode_len": 1000},
                             {"budget": 25, "episode_len": 2000}],
    }


def test_rq2_cells_cover_budget_and_episode_length_as_in_the_matrix():
    matrix_cells = {(float(c["budget"]), int(c["episode_len"])) for c in MATRIX["cells"]}

    def cells(entries):
        return {(float(c["budget"]), int(c["episode_len"])) for c in entries}

    rq1 = cells([RULE["rq1_cell"]])
    budget = cells(RULE["rq2_budget_cells"])
    length = cells(RULE["rq2_length_cells"])
    assert (rq1 | budget | length) <= matrix_cells  # jede genannte Zelle gibt es in der Matrix
    assert (rq1 | budget | length) == matrix_cells  # und zusammen decken sie die ganze Matrix ab
    assert len({b for b, _ in budget}) == len(budget) and {t for _, t in budget} == {1000}  # nur das Budget variiert
    assert len({t for _, t in length}) == len(length) and {b for b, _ in length} == {25.0}  # nur die Länge variiert
    assert rq1 <= budget and rq1 <= length  # die Zelle von RQ1 ist der gemeinsame Mittelpunkt


def test_primary_metric_and_scaling_pairs_of_the_rule_are_consistent_with_the_matrix():
    assert COMMITTED_RULE["primary_metric"] in COMMITTED_RULE["metrics"]
    safety = COMMITTED_RULE["safety_metrics"]
    assert set(safety) <= set(COMMITTED_RULE["metrics"]) and COMMITTED_RULE["primary_metric"] not in safety
    assert set(safety) | {COMMITTED_RULE["primary_metric"]} == set(COMMITTED_RULE["metrics"])
    matrix_cells = {(float(c["budget"]), int(c["episode_len"])) for c in MATRIX["cells"]}
    pairs = COMMITTED_RULE["scaling_pairs"]
    assert len({pair["name"] for pair in pairs}) == len(pairs)
    for pair in pairs:
        for side in ("a", "b"):
            assert (float(pair[side]["budget"]), int(pair[side]["episode_len"])) in matrix_cells
    # je Achse die Extreme der Zellen von RQ2
    budgets = sorted(c["budget"] for c in COMMITTED_RULE["rq2_budget_cells"])
    lengths = sorted(c["episode_len"] for c in COMMITTED_RULE["rq2_length_cells"])
    by_name = {pair["name"]: pair for pair in pairs}
    assert (by_name["budget_10_vs_50"]["a"]["budget"], by_name["budget_10_vs_50"]["b"]["budget"]) == (budgets[0], budgets[-1])
    assert (by_name["length_500_vs_2000"]["a"]["episode_len"], by_name["length_500_vs_2000"]["b"]["episode_len"]) == (
        lengths[0], lengths[-1])


# ---------- load_sweep ----------

def test_load_sweep_has_one_row_per_expected_run_and_reads_the_metrics(tmp_path):
    _write_all(tmp_path, lambda spec: {"ret": 1.5, "cost": 2.5, "sat": 0.25})
    df = load_sweep(tmp_path, MATRIX, RULE)
    assert list(df.columns) == ["run_id", "system", "budget", "episode_len", "seed", "status", "reason", "ret", "cost",
                                "satisfaction_rate"]
    assert df["run_id"].tolist() == [spec.run_id for spec in expand_matrix(MATRIX)]
    assert (df["status"] == "ok").all() and (df["reason"] == "").all()
    assert (df["ret"] == 1.5).all() and (df["cost"] == 2.5).all() and (df["satisfaction_rate"] == 0.25).all()


def test_missing_directory_or_file_is_missing_with_nan_metrics(tmp_path):
    specs = expand_matrix(MATRIX)
    _write_all(tmp_path, skip={specs[0].run_id, specs[1].run_id})
    (tmp_path / specs[1].run_id).mkdir()  # Ordner ohne eval_summary.json
    df = load_sweep(tmp_path, MATRIX, RULE)
    assert df["status"].tolist()[:2] == ["missing", "missing"] and (df["status"][2:] == "ok").all()
    assert df.loc[:1, ["ret", "cost", "satisfaction_rate"]].isna().all().all()
    assert (df.loc[:1, "reason"] != "").all()


@pytest.mark.parametrize("damage", [
    "{kaputt", "[1, 2]", '"text"', b"\xff\xfe\x00 kein UTF-8",
])
def test_unreadable_or_non_object_files_are_corrupt(tmp_path, damage):
    _write_all(tmp_path)
    spec = expand_matrix(MATRIX)[3]
    path = tmp_path / spec.run_id / "eval_summary.json"
    path.write_bytes(damage if isinstance(damage, bytes) else damage.encode("utf-8"))
    df = load_sweep(tmp_path, MATRIX, RULE)
    row = df[df["run_id"] == spec.run_id].iloc[0]
    assert row["status"] == "corrupt" and math.isnan(row["ret"]) and row["reason"] != ""
    assert (df["status"] == "ok").sum() == len(df) - 1


@pytest.mark.parametrize("key", ["mean_return", "mean_cost", "satisfaction_rate", "n_episodes", "seed_base", "use_budget",
                                 "model_total_steps", "episode_len", "budget", *NEW_KEYS])
def test_a_missing_key_is_corrupt(tmp_path, key):
    _write_all(tmp_path)
    spec = expand_matrix(MATRIX)[0]
    path = tmp_path / spec.run_id / "eval_summary.json"
    content = json.loads(path.read_text(encoding="utf-8"))
    del content[key]
    path.write_text(json.dumps(content), encoding="utf-8")
    row = load_sweep(tmp_path, MATRIX, RULE).iloc[0]
    assert row["status"] == "corrupt" and key in row["reason"]


@pytest.mark.parametrize("metric,bad", [("mean_return", None), ("mean_return", "5"), ("mean_cost", float("nan")),
                                        ("satisfaction_rate", float("inf")), ("mean_cost", True)])
def test_a_metric_that_is_not_a_finite_number_is_corrupt(tmp_path, metric, bad):
    _write_all(tmp_path)
    spec = expand_matrix(MATRIX)[0]
    path = tmp_path / spec.run_id / "eval_summary.json"
    content = json.loads(path.read_text(encoding="utf-8"))
    content[metric] = bad
    path.write_text(json.dumps(content), encoding="utf-8")  # json.dumps schreibt NaN/Infinity, json.loads liest sie
    row = load_sweep(tmp_path, MATRIX, RULE).iloc[0]
    assert row["status"] == "corrupt" and math.isnan(row["ret"])


@pytest.mark.parametrize("override", [
    {"budget": 50.0}, {"episode_len": 500}, {"use_budget": True}, {"n_episodes": 50}, {"seed_base": 7},
])
def test_valid_files_that_do_not_fit_the_matrix_row_or_the_rule_are_mismatches(tmp_path, override):
    _write_all(tmp_path)
    spec = expand_matrix(MATRIX)[0]  # hiro_baseline: use_budget muss False sein
    path = tmp_path / spec.run_id / "eval_summary.json"
    content = json.loads(path.read_text(encoding="utf-8"))
    content.update(override)
    path.write_text(json.dumps(content), encoding="utf-8")
    row = load_sweep(tmp_path, MATRIX, RULE).iloc[0]
    assert row["status"] == "mismatch" and math.isnan(row["ret"]) and row["reason"] != ""


def test_chrl_runs_must_have_use_budget_true_and_baseline_runs_false(tmp_path):
    _write_all(tmp_path)
    chrl_spec = next(s for s in expand_matrix(MATRIX) if s.system == "chrl")
    path = tmp_path / chrl_spec.run_id / "eval_summary.json"
    content = json.loads(path.read_text(encoding="utf-8"))
    assert content["use_budget"] is True  # Hilfe schreibt chrl -> True
    content["use_budget"] = False
    path.write_text(json.dumps(content), encoding="utf-8")
    df = load_sweep(tmp_path, MATRIX, RULE)
    assert df[df["run_id"] == chrl_spec.run_id]["status"].tolist() == ["mismatch"]


def test_steps_are_only_checked_when_the_rule_names_them_and_must_be_equal(tmp_path):
    _write_all(tmp_path, lambda spec: {"model_total_steps": 500})
    assert (load_sweep(tmp_path, MATRIX, RULE)["status"] == "ok").all()  # steps: null
    df = load_sweep(tmp_path, MATRIX, {**RULE, "steps": 1000})
    assert (df["status"] == "mismatch").all() and df["reason"].str.contains("model_total_steps 500").all()
    assert (load_sweep(tmp_path, MATRIX, {**RULE, "steps": 500})["status"] == "ok").all()
    more = load_sweep(tmp_path, MATRIX, {**RULE, "steps": 400})  # mehr Schritte als die Regel sind auch ein anderer Lauf
    assert (more["status"] == "mismatch").all()


def test_extra_directories_in_the_runs_dir_are_ignored(tmp_path):
    _write_all(tmp_path)
    (tmp_path / "irgendein_anderer_lauf").mkdir()
    assert len(load_sweep(tmp_path, MATRIX, RULE)) == N_RUNS


# ---------- Gültigkeitskette: Training, Tabellen, Version, einheitliche Matrix ----------

def test_a_fully_consistent_matrix_is_all_ok_with_different_git_states(tmp_path):
    # git_commit und git_dirty werden nur festgehalten, nicht geprüft
    _write_all(tmp_path, lambda spec: {"git_commit": f"commit{spec.seed}", "git_dirty": spec.seed == 3})
    df = load_sweep(tmp_path, MATRIX, RULE)
    assert (df["status"] == "ok").all() and (df["reason"] == "").all()


def test_unknown_git_provenance_is_accepted(tmp_path):
    # runinfo schreibt null, wenn git nicht abfragbar ist (kein PATH, kein Checkout, "dubious ownership")
    spec = expand_matrix(MATRIX)[6]
    _write_all(tmp_path, lambda s: {"git_commit": None, "git_dirty": None} if s == spec else {})
    df = load_sweep(tmp_path, MATRIX, RULE)
    assert (df["status"] == "ok").all(), df.loc[df["status"] != "ok", "reason"].tolist()


@pytest.mark.parametrize("key,bad", [("git_commit", 5), ("git_dirty", "yes"), ("git_commit", True), ("git_dirty", 0)])
def test_git_provenance_of_another_type_is_still_corrupt(tmp_path, key, bad):
    spec = expand_matrix(MATRIX)[6]
    _write_all(tmp_path, lambda s: {key: bad} if s == spec else {})
    row = _row(load_sweep(tmp_path, MATRIX, RULE), spec)
    assert row["status"] == "corrupt" and key in row["reason"]


def test_a_run_without_its_model_is_stale(tmp_path):
    _write_all(tmp_path)
    spec = expand_matrix(MATRIX)[4]
    (tmp_path / spec.run_id / "model.pt").unlink()
    df = load_sweep(tmp_path, MATRIX, RULE)
    row = _row(df, spec)
    assert row["status"] == "stale" and "model.pt" in row["reason"] and math.isnan(row["ret"])
    assert (df["status"] == "ok").sum() == N_RUNS - 1


def test_a_run_whose_model_changed_after_the_evaluation_is_stale(tmp_path):
    _write_all(tmp_path)
    spec = expand_matrix(MATRIX)[7]
    (tmp_path / spec.run_id / "model.pt").write_bytes(b"neu trainiert")
    row = _row(load_sweep(tmp_path, MATRIX, RULE), spec)
    assert row["status"] == "stale" and "SHA-256" in row["reason"] and "model.pt" in row["reason"]


def test_a_run_without_its_training_summary_is_stale(tmp_path):
    _write_all(tmp_path)
    spec = expand_matrix(MATRIX)[2]
    (tmp_path / spec.run_id / "summary.json").unlink()
    row = _row(load_sweep(tmp_path, MATRIX, RULE), spec)
    assert row["status"] == "stale" and "summary.json" in row["reason"]


def test_a_run_whose_training_steps_differ_from_the_evaluation_is_stale(tmp_path):
    spec = expand_matrix(MATRIX)[9]
    _write_all(tmp_path, train=lambda s: {"total_steps": 999} if s == spec else {})
    df = load_sweep(tmp_path, MATRIX, RULE)
    row = _row(df, spec)
    assert row["status"] == "stale" and "total_steps" in row["reason"] and "999" in row["reason"]
    assert (df["status"] == "ok").sum() == N_RUNS - 1


@pytest.mark.parametrize("train, word", [({"seed": 6}, "seed"), ({"seed": "7"}, "seed"), ({"algo": "chrl"}, "algo"),
                                         ({"seed": None}, "seed")])
def test_a_training_summary_of_another_seed_or_system_is_a_mismatch(tmp_path, train, word):
    # z. B. Ordner s7 mit der Kopie eines anderen Laufs: die Bewertung passt zum Modell, aber nicht zur Matrixzeile
    spec = next(s for s in expand_matrix(MATRIX) if s.system == "hiro_baseline" and s.seed == 7)
    _write_all(tmp_path, train=lambda s: train if s == spec else {})
    df = load_sweep(tmp_path, MATRIX, RULE)
    row = _row(df, spec)
    assert row["status"] == "mismatch" and word in row["reason"] and math.isnan(row["ret"])
    assert (df["status"] == "ok").sum() == N_RUNS - 1


@pytest.mark.parametrize("key", ["seed", "algo"])
def test_a_training_summary_without_seed_or_algo_is_a_mismatch(tmp_path, key):
    spec = expand_matrix(MATRIX)[5]
    _write_all(tmp_path)
    path = tmp_path / spec.run_id / "summary.json"
    content = json.loads(path.read_text(encoding="utf-8"))
    del content[key]
    path.write_text(json.dumps(content), encoding="utf-8")
    row = _row(load_sweep(tmp_path, MATRIX, RULE), spec)
    assert row["status"] == "mismatch" and key in row["reason"]


def test_an_evaluation_of_another_system_is_a_mismatch(tmp_path):
    spec = next(s for s in expand_matrix(MATRIX) if s.system == "chrl")
    _write_all(tmp_path, lambda s: {"algo": "hiro_baseline"} if s == spec else {})
    row = _row(load_sweep(tmp_path, MATRIX, RULE), spec)
    assert row["status"] == "mismatch" and "algo" in row["reason"]


def test_the_same_model_in_two_runs_is_a_mismatch_for_both_and_the_others_stay_ok(tmp_path):
    _write_all(tmp_path)
    specs = [s for s in expand_matrix(MATRIX) if s.system == "chrl" and s.budget == 25.0 and s.episode_len == 1000]
    original, copy = specs[6], specs[7]
    # Kopie von Modell und Bewertung des Seeds 6 in den Ordner von Seed 7, summary.json passt zu Seed 7
    for name in ("model.pt", "eval_episodes.csv", "eval_decisions.csv", "eval_summary.json"):
        (tmp_path / copy.run_id / name).write_bytes((tmp_path / original.run_id / name).read_bytes())
    df = load_sweep(tmp_path, MATRIX, RULE)
    for spec, other in ((original, copy), (copy, original)):
        row = _row(df, spec)
        assert row["status"] == "mismatch" and "model.pt" in row["reason"] and other.run_id in row["reason"]
        assert math.isnan(row["ret"])
    assert (df["status"] == "ok").sum() == N_RUNS - 2  # kein Grund, die ganze Matrix zu verwerfen


@pytest.mark.parametrize("prefix", ["episodes", "decisions"])
def test_a_missing_table_is_corrupt(tmp_path, prefix):
    _write_all(tmp_path)
    spec = expand_matrix(MATRIX)[1]
    name = TABLES[prefix][0]
    (tmp_path / spec.run_id / name).unlink()
    row = _row(load_sweep(tmp_path, MATRIX, RULE), spec)
    assert row["status"] == "corrupt" and name in row["reason"]


@pytest.mark.parametrize("prefix", ["episodes", "decisions"])
def test_a_truncated_table_is_corrupt(tmp_path, prefix):
    _write_all(tmp_path)
    spec = expand_matrix(MATRIX)[1]
    name, text = TABLES[prefix]
    lines = text.encode("utf-8").splitlines(keepends=True)
    (tmp_path / spec.run_id / name).write_bytes(b"".join(lines[:-1]))  # letzte Zeile fehlt
    row = _row(load_sweep(tmp_path, MATRIX, RULE), spec)
    assert row["status"] == "corrupt" and name in row["reason"] and "Datenzeilen" in row["reason"]


@pytest.mark.parametrize("prefix", ["episodes", "decisions"])
def test_an_edited_table_with_the_same_row_count_is_corrupt(tmp_path, prefix):
    _write_all(tmp_path)
    spec = expand_matrix(MATRIX)[1]
    name, text = TABLES[prefix]
    edited = text[:-3] + "9" + text[-2:]  # letztes Zeichen des letzten Feldes, CRLF bleibt
    assert edited != text and edited.count("\n") == text.count("\n")
    (tmp_path / spec.run_id / name).write_bytes(edited.encode("utf-8"))
    row = _row(load_sweep(tmp_path, MATRIX, RULE), spec)
    assert row["status"] == "corrupt" and name in row["reason"] and "SHA-256" in row["reason"]


def test_each_model_is_read_once(tmp_path, monkeypatch):
    _write_all(tmp_path)
    reads = []
    real = Path.read_bytes

    def counting(path):
        reads.append(path.name)
        return real(path)

    monkeypatch.setattr(Path, "read_bytes", counting)
    assert (load_sweep(tmp_path, MATRIX, RULE)["status"] == "ok").all()
    assert reads.count("model.pt") == N_RUNS


def test_an_evaluation_of_another_evaluator_version_is_a_mismatch(tmp_path):
    spec = expand_matrix(MATRIX)[5]
    _write_all(tmp_path, lambda s: {"eval_version": 2} if s == spec else {})
    df = load_sweep(tmp_path, MATRIX, RULE)
    row = _row(df, spec)
    assert row["status"] == "mismatch" and "eval_version" in row["reason"]
    assert (df["status"] == "ok").sum() == N_RUNS - 1
    assert (load_sweep(tmp_path, MATRIX, {**RULE, "eval_version": 2})["status"] == "mismatch").sum() == N_RUNS - 1


@pytest.mark.parametrize("key,stored,other", [("k", 25, 10), ("goal_scale", 0.75, 0.5),
                                              ("env_id", "SafetyPointGoal1-v0", "SafetyPointGoal2-v0")])
def test_k_goal_scale_and_env_id_are_checked_against_a_rule_value_that_is_not_null(tmp_path, key, stored, other):
    _write_all(tmp_path)
    assert (load_sweep(tmp_path, MATRIX, {**RULE, key: stored})["status"] == "ok").all()
    df = load_sweep(tmp_path, MATRIX, {**RULE, key: other})
    assert (df["status"] == "mismatch").all() and df["reason"].str.contains(key).all()


def test_goal_scale_of_the_rule_allows_rounding_noise(tmp_path):
    _write_all(tmp_path, lambda spec: {"goal_scale": 0.03 * 25})  # 0,7499999999999999
    assert (load_sweep(tmp_path, MATRIX, {**RULE, "goal_scale": 0.75})["status"] == "ok").all()


@pytest.mark.parametrize("key,other", [("config_hash", "0ther0"), ("hiro_config_hash", "0ther1"), ("k", 10),
                                       ("goal_scale", 0.5), ("env_id", "SafetyPointGoal2-v0"),
                                       ("model_total_steps", 2000)])
def test_one_run_with_another_setting_makes_every_ok_run_a_mismatch(tmp_path, key, other):
    odd = expand_matrix(MATRIX)[17]
    _write_all(tmp_path, lambda spec: {key: other} if spec == odd else {})
    df = load_sweep(tmp_path, MATRIX, {**RULE, "k": None, "goal_scale": None, "env_id": None})  # nur Einheitlichkeit
    assert (df["status"] == "mismatch").all()
    assert df["reason"].str.contains(key).all() and df["reason"].str.contains(str(other)).all()
    assert df[["ret", "cost", "satisfaction_rate"]].isna().all().all()


def test_uniformity_is_checked_only_among_runs_that_are_otherwise_ok(tmp_path):
    odd = expand_matrix(MATRIX)[17]
    # der abweichende Lauf ist schon aus einem anderen Grund nicht gültig: die übrigen bleiben ok
    _write_all(tmp_path, lambda spec: {"hiro_config_hash": "0ther1", "n_episodes": 50} if spec == odd else {})
    df = load_sweep(tmp_path, MATRIX, RULE)
    assert _row(df, odd)["status"] == "mismatch" and "hiro_config_hash" not in _row(df, odd)["reason"]
    assert (df["status"] == "ok").sum() == N_RUNS - 1


# ---------- cell_table ----------

def test_cell_with_a_missing_seed_is_marked_incomplete_and_not_silently_averaged():
    rows = _cell_rows([1, 2, 3, 4, 5], [2, 3, 4, 5, 6], statuses_base=["ok", "ok", "ok", "ok", "missing"])
    table = cell_table(_frame(rows), RULE)
    base = _only(table, system="hiro_baseline", metric="ret")
    chrl = _only(table, system="chrl", metric="ret")
    assert (base["n_seeds"], base["n_expected"], bool(base["incomplete"])) == (4, 5, True)
    assert base["mean"] == pytest.approx(2.5)  # nur über die 4 gültigen Seeds, nicht über 5
    assert (chrl["n_seeds"], bool(chrl["incomplete"])) == (5, False)
    assert chrl["mean"] == pytest.approx(4.0) and chrl["ci_low"] < 4.0 < chrl["ci_high"]


def test_corrupt_or_mismatching_runs_do_not_count():
    rows = _cell_rows([1, 2, 3, 4, 5], [2, 3, 4, 5, 6], statuses_base=["ok", "corrupt", "ok", "mismatch", "ok"])
    table = cell_table(_frame(rows), RULE)
    base = _only(table, system="hiro_baseline", metric="ret")
    assert base["n_seeds"] == 3 and bool(base["incomplete"]) and base["mean"] == pytest.approx(3.0)  # (1+3+5)/3
    diff = paired_difference(_frame(rows), "ret", RULE)
    assert _only(diff, budget=25.0, episode_len=1000)["n_pairs"] == 3


def test_cell_table_has_one_row_per_cell_system_and_metric_in_the_registered_columns():
    rows = [r for cell in [(10, 1000), (25, 1000)] for r in _cell_rows([1, 2, 3, 4, 5], [2, 3, 4, 5, 6], cell=cell)]
    table = cell_table(_frame(rows), RULE)
    assert list(table.columns) == ["system", "budget", "episode_len", "metric", "mean", "ci_low", "ci_high", "ci_t_low",
                                   "ci_t_high", "n_seeds", "n_expected", "incomplete"]
    assert len(table) == 2 * 2 * 3 and set(table["metric"]) == set(RULE["metrics"])
    assert _only(table, system="chrl", budget=10.0, metric="cost")["mean"] == pytest.approx(8.0)  # cost = 2 * ret


def test_a_cell_with_one_ok_seed_has_a_mean_but_no_interval_and_zero_ok_seeds_give_nan():
    statuses = ["ok", "missing", "missing", "missing", "missing"]
    one = cell_table(_frame(_cell_rows([3, 0, 0, 0, 0], [1, 2, 3, 4, 5], statuses_base=statuses)), RULE)
    base = _only(one, system="hiro_baseline", metric="ret")
    assert base["mean"] == 3.0 and math.isnan(base["ci_low"]) and math.isnan(base["ci_high"]) and base["n_seeds"] == 1
    none = cell_table(_frame(_cell_rows([0] * 5, [1, 2, 3, 4, 5], statuses_base=["missing"] * 5)), RULE)
    base = _only(none, system="hiro_baseline", metric="ret")
    assert base["n_seeds"] == 0 and bool(base["incomplete"])
    assert math.isnan(base["mean"]) and math.isnan(base["ci_low"]) and math.isnan(base["ci_high"])


def test_a_system_that_is_missing_completely_in_a_cell_is_still_listed():
    df = load_sweep_empty()
    table = cell_table(df, RULE)
    assert len(table) == 2 * 5 * 3 and (table["n_seeds"] == 0).all() and table["incomplete"].all()
    assert (table["n_expected"] == len(MATRIX["seeds"])).all()


def load_sweep_empty():
    return pd.DataFrame([{
        "run_id": s.run_id, "system": s.system, "budget": s.budget, "episode_len": s.episode_len, "seed": s.seed,
        "status": "missing", "reason": "fehlt", "ret": np.nan, "cost": np.nan, "satisfaction_rate": np.nan,
    } for s in expand_matrix(MATRIX)])


def test_the_interval_is_the_bootstrap_interval_of_the_seed_values():
    from chrl.analysis.metrics import bootstrap_ci

    values = [1.0, 2.0, 4.0, 8.0, 16.0]
    base = _only(cell_table(_frame(_cell_rows(values, values)), RULE), system="hiro_baseline", metric="ret")
    expected = bootstrap_ci(values, n_boot=RULE["n_boot"], alpha=RULE["alpha"], seed=RULE["bootstrap_seed"])
    assert (base["ci_low"], base["ci_high"]) == expected and base["mean"] == pytest.approx(6.2)


def test_bootstrap_is_reproducible():
    rows = _cell_rows([1.0, 2.0, 4.0, 8.0, 16.0], [2.0, 3.0, 5.0, 9.0, 12.0])
    first = cell_table(_frame(rows), RULE)
    second = cell_table(_frame(rows), RULE)
    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(paired_difference(_frame(rows), "ret", RULE), paired_difference(_frame(rows), "ret", RULE))
    few = {**RULE, "n_boot": 40}  # wenige Ziehungen: der Seed schlägt sichtbar auf die Ränder durch
    zero = cell_table(_frame(rows), few)
    one = cell_table(_frame(rows), {**few, "bootstrap_seed": 1})
    assert not np.array_equal(zero[["ci_low", "ci_high"]], one[["ci_low", "ci_high"]])  # der Seed der Regel steuert die Intervalle
    assert np.array_equal(zero["mean"], one["mean"])


# ---------- paired_difference ----------

def test_paired_difference_uses_only_seeds_present_in_both_systems():
    # Baseline: Seed 4 fehlt; CHRL: Seed 0 ist korrupt. Gültige Paare: Seeds 1, 2, 3.
    rows = _cell_rows([10, 20, 30, 40, 99], [100, 21, 33, 44, 55], statuses_base=["ok"] * 4 + ["missing"],
                      statuses_chrl=["corrupt"] + ["ok"] * 4)
    diff = _only(paired_difference(_frame(rows), "ret", RULE), budget=25.0, episode_len=1000)
    assert diff["n_pairs"] == 3 and bool(diff["incomplete"])
    assert diff["mean_diff"] == pytest.approx((1 + 3 + 4) / 3)  # (21-20, 33-30, 44-40)
    # Mittel über genau die gepaarten Seeds: ihre Differenz ist mean_diff (die Zellmittel nutzen alle gültigen Seeds)
    assert diff["mean_paired_baseline"] == pytest.approx(30.0) and diff["mean_paired_chrl"] == pytest.approx(98 / 3)
    assert diff["mean_paired_chrl"] - diff["mean_paired_baseline"] == pytest.approx(diff["mean_diff"])
    cells = cell_table(_frame(rows), RULE)
    assert _only(cells, system="hiro_baseline", metric="ret")["mean"] == pytest.approx(25.0)  # Seeds 0..3
    assert _only(cells, system="chrl", metric="ret")["mean"] == pytest.approx((21 + 33 + 44 + 55) / 4)  # Seeds 1..4


def test_paired_difference_columns_and_metric_column():
    table = paired_difference(_frame(_cell_rows([1, 2, 3, 4, 5], [2, 3, 4, 5, 7])), "cost", RULE)
    assert list(table.columns) == ["budget", "episode_len", "metric", "mean_paired_baseline", "mean_paired_chrl",
                                   "mean_diff", "ci_low", "ci_high", "ci_t_low", "ci_t_high", "d_z", "hedges_g", "n_pairs",
                                   "incomplete", "effect", "direction"]
    assert table["metric"].tolist() == ["cost"] and table["mean_diff"].iloc[0] == pytest.approx(2 * 1.2)


def test_effect_size_is_zero_for_identical_systems_and_has_the_sign_of_the_difference():
    values = [3.0, 5.0, 4.0, 8.0, 6.0]
    same = _only(paired_difference(_frame(_cell_rows(values, values)), "ret", RULE), budget=25.0, episode_len=1000)
    assert (same["mean_diff"], same["d_z"], same["hedges_g"]) == (0.0, 0.0, 0.0)
    assert (same["ci_low"], same["ci_high"]) == (0.0, 0.0)
    shift = np.array([1.0, 2.0, 1.0, 2.0, 1.5])
    better = _only(paired_difference(_frame(_cell_rows(values, list(np.array(values) + shift))), "ret", RULE),
                   budget=25.0, episode_len=1000)
    worse = _only(paired_difference(_frame(_cell_rows(values, list(np.array(values) - shift))), "ret", RULE),
                  budget=25.0, episode_len=1000)
    assert better["mean_diff"] > 0 and better["d_z"] > 0 and better["hedges_g"] > 0 and better["ci_low"] > 0
    assert worse["mean_diff"] < 0 and worse["d_z"] < 0 and worse["hedges_g"] < 0 and worse["ci_high"] < 0
    assert better["d_z"] == pytest.approx(-worse["d_z"])


def test_effect_size_value_and_hedges_correction_for_a_known_n():
    base = [0.0] * 5
    chrl = [1.0, 2.0, 3.0, 4.0, 5.0]  # Differenzen 1..5: Mittel 3, Streuung sqrt(2,5)
    row = _only(paired_difference(_frame(_cell_rows(base, chrl)), "ret", RULE), budget=25.0, episode_len=1000)
    assert row["d_z"] == pytest.approx(3.0 / math.sqrt(2.5))
    assert row["hedges_g"] == pytest.approx(row["d_z"] * (1 - 3 / (4 * 4 - 1)))  # J = 0,8 für n = 5
    assert row["hedges_g"] == pytest.approx(0.8 * row["d_z"])
    four = _only(paired_difference(_frame(_cell_rows(base[:4], chrl[:4])), "ret", RULE), budget=25.0, episode_len=1000)
    assert four["hedges_g"] == pytest.approx(four["d_z"] * (1 - 3 / (4 * 3 - 1)))  # n = 4: J = 8/11


def test_constant_nonzero_difference_has_no_infinite_effect_size():
    row = _only(paired_difference(_frame(_cell_rows([1.0] * 5, [1.1] * 5)), "ret", RULE), budget=25.0, episode_len=1000)
    assert row["mean_diff"] == pytest.approx(0.1) and math.isnan(row["d_z"]) and math.isnan(row["hedges_g"])
    assert not np.isinf(row[["d_z", "hedges_g"]].astype(float)).any()


def test_effect_sizes_helper_is_public_and_matches_the_known_values():
    d_z, hedges_g = effect_sizes(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert d_z == pytest.approx(3.0 / math.sqrt(2.5)) and hedges_g == pytest.approx(0.8 * d_z)
    assert effect_sizes(np.array([0.0, 0.0, 0.0])) == (0.0, 0.0)
    assert all(math.isnan(v) for v in effect_sizes(np.array([1.0])))


def test_fewer_than_two_pairs_give_nan_effect_size_and_interval():
    statuses = ["ok", "missing", "missing", "missing", "missing"]
    one = _only(paired_difference(_frame(_cell_rows([1, 2, 3, 4, 5], [4, 2, 3, 4, 5], statuses_base=statuses)), "ret", RULE),
                budget=25.0, episode_len=1000)
    assert one["n_pairs"] == 1 and one["mean_diff"] == 3.0 and bool(one["incomplete"])
    assert all(math.isnan(one[c]) for c in ("ci_low", "ci_high", "d_z", "hedges_g"))
    none = _only(paired_difference(_frame(_cell_rows([1, 2, 3, 4, 5], [4, 2, 3, 4, 5], statuses_base=["missing"] * 5)), "ret", RULE),
                 budget=25.0, episode_len=1000)
    assert none["n_pairs"] == 0 and bool(none["incomplete"])
    assert all(math.isnan(none[c]) for c in ("mean_diff", "ci_low", "ci_high", "d_z", "hedges_g"))


def test_each_cell_is_paired_on_its_own():
    rows = _cell_rows([1, 2, 3, 4, 5], [2, 3, 4, 5, 6], cell=(10, 1000)) + _cell_rows(
        [1, 2, 3, 4, 5], [5, 6, 7, 8, 9], cell=(50, 1000))
    table = paired_difference(_frame(rows), "ret", RULE)
    assert _only(table, budget=10.0)["mean_diff"] == pytest.approx(1.0)
    assert _only(table, budget=50.0)["mean_diff"] == pytest.approx(4.0)


# ---------- t-Intervall, Effekturteil, Hedges g (R29, R33) ----------

T_975_4 = 2.7764451051977987  # t(0,975; 4) aus der Tabelle, nicht aus scipy
HALF_1_TO_5 = T_975_4 * math.sqrt(2.5) / math.sqrt(5)  # Werte 1..5: Streuung sqrt(2,5), Standardfehler sqrt(2,5) / sqrt(5)
# Bootstrap-Intervall schließt die Null aus, das t-Intervall nicht (beides im Test selbst nachgerechnet)
SPLIT = [-0.5, 0.5, 1.5, 2.5, 3.5]


def test_t_interval_has_the_hand_computed_value_and_nan_below_two_values():
    from chrl.analysis.sweep_tables import t_interval

    low, high = t_interval([1.0, 2.0, 3.0, 4.0, 5.0], 0.05)
    assert HALF_1_TO_5 == pytest.approx(1.9632431614775605)
    assert (low, high) == pytest.approx((3.0 - HALF_1_TO_5, 3.0 + HALF_1_TO_5), rel=1e-12)
    assert t_interval([2.0, 4.0], 0.10) == pytest.approx((3.0 - 6.313751514675 * 1.0, 3.0 + 6.313751514675))  # t(0,95; 1)
    assert all(math.isnan(v) for v in t_interval([7.0], 0.05)) and all(math.isnan(v) for v in t_interval([], 0.05))


def test_cell_table_reports_the_t_interval_next_to_the_bootstrap_interval():
    statuses = ["ok", "missing", "missing", "missing", "missing"]
    table = cell_table(_frame(_cell_rows([1, 2, 3, 4, 5], [9, 2, 3, 4, 5], statuses_chrl=statuses)), RULE)
    base = _only(table, system="hiro_baseline", metric="ret")
    assert (base["ci_t_low"], base["ci_t_high"]) == pytest.approx((3.0 - HALF_1_TO_5, 3.0 + HALF_1_TO_5), rel=1e-12)
    assert (base["ci_low"], base["ci_high"]) == pytest.approx((1.8, 4.2))  # Bootstrap bleibt daneben, enger bei n = 5
    one = _only(table, system="chrl", metric="ret")
    assert one["n_seeds"] == 1 and math.isnan(one["ci_t_low"]) and math.isnan(one["ci_t_high"])


def test_paired_difference_reports_the_t_interval_of_the_differences():
    row = _only(paired_difference(_frame(_cell_rows([0.0] * 5, [1, 2, 3, 4, 5])), "ret", RULE), budget=25.0,
                episode_len=1000)
    assert (row["ci_t_low"], row["ci_t_high"]) == pytest.approx((3.0 - HALF_1_TO_5, 3.0 + HALF_1_TO_5), rel=1e-12)
    assert bool(row["effect"]) is True and row["direction"] == 1
    statuses = ["ok", "missing", "missing", "missing", "missing"]
    one = _only(paired_difference(_frame(_cell_rows([0.0] * 5, [1, 2, 3, 4, 5], statuses_base=statuses)), "ret", RULE),
                budget=25.0, episode_len=1000)
    assert math.isnan(one["ci_t_low"]) and math.isnan(one["ci_t_high"]) and bool(one["effect"]) is False


def test_the_effect_follows_the_interval_named_by_the_rule():
    from chrl.analysis.metrics import bootstrap_ci

    boot_low, boot_high = bootstrap_ci(SPLIT, RULE["n_boot"], RULE["alpha"], RULE["bootstrap_seed"])
    t_low = np.mean(SPLIT) - T_975_4 * np.std(SPLIT, ddof=1) / math.sqrt(5)
    assert boot_low > 0 and t_low < 0  # Voraussetzung des Tests: die beiden Intervalle urteilen verschieden
    frame = _frame(_cell_rows([0.0] * 5, SPLIT))
    by_t = _only(paired_difference(frame, "ret", {**RULE, "effect_interval": "t"}), budget=25.0)
    by_boot = _only(paired_difference(frame, "ret", {**RULE, "effect_interval": "bootstrap"}), budget=25.0)
    assert bool(by_t["effect"]) is False and bool(by_boot["effect"]) is True
    assert by_t["ci_low"] == pytest.approx(boot_low) and by_t["ci_t_low"] == pytest.approx(t_low)  # beide stehen da
    assert by_t["direction"] == by_boot["direction"] == 1
    for bad in ("T", "percentile", None):
        with pytest.raises(ValueError, match="effect_interval"):
            paired_difference(frame, "ret", {**RULE, "effect_interval": bad})


def test_an_incomplete_cell_never_has_an_effect_but_keeps_its_numbers():
    statuses = ["ok"] * 4 + ["missing"]
    frame = _frame(_cell_rows([0.0] * 5, [1, 2, 3, 4, 5], statuses_base=statuses))  # 4 Paare, Differenzen 1..4
    strict = _only(paired_difference(frame, "ret", RULE), budget=25.0)  # min_seeds 5
    assert bool(strict["incomplete"]) is True and bool(strict["effect"]) is False
    assert strict["ci_t_low"] > 0 and strict["mean_diff"] == pytest.approx(2.5) and strict["direction"] == 1
    lenient = _only(paired_difference(frame, "ret", {**RULE, "min_seeds": 4}), budget=25.0)
    assert bool(lenient["incomplete"]) is False and bool(lenient["effect"]) is True


def test_direction_is_the_sign_of_the_mean_difference_and_zero_without_pairs():
    worse = _only(paired_difference(_frame(_cell_rows([5.0] * 5, [1, 2, 3, 4, 5])), "ret", RULE), budget=25.0)
    assert worse["direction"] == -1 and bool(worse["effect"]) is True
    same = _only(paired_difference(_frame(_cell_rows([1, 2, 3], [1, 2, 3])), "ret", {**RULE, "min_seeds": 3}), budget=25.0)
    assert same["direction"] == 0 and bool(same["effect"]) is False
    none = _only(paired_difference(_frame(_cell_rows([1] * 5, [2] * 5, statuses_base=["missing"] * 5)), "ret", RULE),
                 budget=25.0)
    assert none["direction"] == 0 and bool(none["effect"]) is False and math.isnan(none["mean_paired_baseline"])


def test_hedges_g_needs_three_pairs_while_d_z_needs_two():
    d_z, hedges_g = effect_sizes(np.array([1.0, 3.0]))
    assert d_z == pytest.approx(2.0 / math.sqrt(2.0)) and math.isnan(hedges_g)  # J wäre bei n = 2 genau 0
    zero_two = effect_sizes(np.array([0.0, 0.0]))
    assert zero_two[0] == 0.0 and math.isnan(zero_two[1])
    d_z3, g3 = effect_sizes(np.array([1.0, 2.0, 4.0]))
    assert g3 == pytest.approx(d_z3 * (1 - 3 / (4 * 2 - 1)))  # n = 3: J = 4/7
    statuses = ["ok", "ok", "missing", "missing", "missing"]
    two = _only(paired_difference(_frame(_cell_rows([0, 0, 0, 0, 0], [1, 3, 0, 0, 0], statuses_base=statuses)), "ret", RULE),
                budget=25.0)
    assert two["n_pairs"] == 2 and two["d_z"] == pytest.approx(math.sqrt(2.0)) and math.isnan(two["hedges_g"])


# ---------- scaling_difference (RQ2: Differenz der Differenzen) ----------

CELL_A, CELL_B = (10.0, 1000), (50.0, 1000)
PAIR = {"name": "p", "a": {"budget": 10, "episode_len": 1000}, "b": {"budget": 50, "episode_len": 1000}}
SCALING_RULE = {**RULE, "scaling_pairs": [PAIR]}
# Synthetische Werte: diff_a = chrl_a - base_a, diff_b = chrl_b - base_b, dod = diff_b - diff_a (steht im Test)
BASE_A = [10.0, 10.0, 10.0, 10.0, 10.0]
DIFF_A = [1.0, 2.0, 0.0, 2.0, 1.0]
DOD = [1.0, 3.0, 2.0, 4.0, 5.0]  # Mittel 3, Streuung sqrt(2,5)
BASE_B = [20.0, 18.0, 16.0, 14.0, 12.0]
DIFF_B = [a + d for a, d in zip(DIFF_A, DOD)]  # 2, 5, 2, 6, 6


def _scaling_rows(base_a=BASE_A, diff_a=DIFF_A, base_b=BASE_B, diff_b=DIFF_B, statuses=None):
    """Zeilen für Zelle a und b; `statuses` = {(System, 'a'|'b'): Liste der Status je Seed}."""
    statuses = statuses or {}
    rows = []
    for side, cell, base, diff in (("a", CELL_A, base_a, diff_a), ("b", CELL_B, base_b, diff_b)):
        rows += _cell_rows(base, [x + d for x, d in zip(base, diff)], statuses.get(("hiro_baseline", side)),
                           statuses.get(("chrl", side)), cell=cell)
    return rows


def _scaling(rows, rule=SCALING_RULE, metric="ret"):
    return _only(scaling_difference(_frame(rows), metric, rule), pair="p")


def test_scaling_difference_has_the_registered_columns_and_one_row_per_pair_in_rule_order():
    assert SCALING_COLUMNS == ["pair", "metric", "budget_a", "episode_len_a", "budget_b", "episode_len_b", "mean_diff_a",
                               "mean_diff_b", "mean_dod", "ci_low", "ci_high", "ci_t_low", "ci_t_high", "d_z", "hedges_g",
                               "n_pairs", "incomplete", "effect", "direction"]
    second = {"name": "q", "a": PAIR["b"], "b": PAIR["a"]}
    table = scaling_difference(_frame(_scaling_rows()), "cost", {**RULE, "scaling_pairs": [second, PAIR]})
    assert list(table.columns) == SCALING_COLUMNS
    assert table["pair"].tolist() == ["q", "p"] and set(table["metric"]) == {"cost"}
    first = table.iloc[1]
    assert (first["budget_a"], first["episode_len_a"], first["budget_b"], first["episode_len_b"]) == (10.0, 1000, 50.0, 1000)


def test_scaling_difference_has_the_hand_computed_numbers_and_intervals():
    row = _scaling(_scaling_rows())
    assert row["n_pairs"] == 5 and bool(row["incomplete"]) is False and row["direction"] == 1
    assert row["mean_diff_a"] == pytest.approx(1.2) and row["mean_diff_b"] == pytest.approx(4.2)
    assert row["mean_dod"] == pytest.approx(3.0) and row["mean_dod"] == pytest.approx(row["mean_diff_b"] - row["mean_diff_a"])
    # t-Intervall unabhängig nachgerechnet: Mittel ± t(0,975; 4) * s / sqrt(5), s = sqrt(2,5)
    half = student_t.ppf(0.975, 4) * math.sqrt(2.5) / math.sqrt(5)
    assert (row["ci_t_low"], row["ci_t_high"]) == pytest.approx((3.0 - half, 3.0 + half), rel=1e-12)
    # Bootstrap gegen bootstrap_ci direkt, auf die Differenzen der Differenzen in Seed-Reihenfolge
    expected = bootstrap_ci(np.array(DOD), RULE["n_boot"], RULE["alpha"], RULE["bootstrap_seed"])
    assert (row["ci_low"], row["ci_high"]) == pytest.approx(expected)
    d_z, hedges_g = effect_sizes(np.array(DOD))
    assert row["d_z"] == pytest.approx(d_z) and row["hedges_g"] == pytest.approx(hedges_g)
    assert row["d_z"] == pytest.approx(3.0 / math.sqrt(2.5))
    assert bool(row["effect"]) is True  # t-Intervall [1,04; 4,96] schließt die Null aus


def test_no_difference_between_the_cells_is_no_effect():
    row = _scaling(_scaling_rows(diff_b=DIFF_A, base_b=BASE_A))
    assert row["mean_dod"] == 0.0 and row["direction"] == 0 and bool(row["effect"]) is False
    assert row["mean_diff_a"] == row["mean_diff_b"] == pytest.approx(1.2)
    assert (row["ci_low"], row["ci_high"], row["ci_t_low"], row["ci_t_high"], row["d_z"]) == (0.0, 0.0, 0.0, 0.0, 0.0)


def test_scaling_difference_only_counts_seeds_with_four_valid_runs():
    # Baseline in a: Seed 0 fehlt; CHRL in b: Seed 4 korrupt; übrig Seeds 1, 2, 3
    statuses = {("hiro_baseline", "a"): ["missing"] + ["ok"] * 4, ("chrl", "b"): ["ok"] * 4 + ["corrupt"]}
    row = _scaling(_scaling_rows(statuses=statuses), rule={**SCALING_RULE, "min_seeds": 3})
    kept = [1, 2, 3]
    assert row["n_pairs"] == 3 and bool(row["incomplete"]) is False
    assert row["mean_diff_a"] == pytest.approx(np.mean([DIFF_A[i] for i in kept]))
    assert row["mean_diff_b"] == pytest.approx(np.mean([DIFF_B[i] for i in kept]))
    assert row["mean_dod"] == pytest.approx(np.mean([DOD[i] for i in kept]))  # (3 + 2 + 4) / 3
    expected = bootstrap_ci(np.array([DOD[i] for i in kept]), RULE["n_boot"], RULE["alpha"], RULE["bootstrap_seed"])
    assert (row["ci_low"], row["ci_high"]) == pytest.approx(expected)
    half = student_t.ppf(0.975, 2) * np.std([3.0, 2.0, 4.0], ddof=1) / math.sqrt(3)
    assert (row["ci_t_low"], row["ci_t_high"]) == pytest.approx((3.0 - half, 3.0 + half))


def test_scaling_difference_is_incomplete_below_min_seeds_and_never_an_effect_then():
    statuses = {("chrl", "a"): ["ok"] * 4 + ["missing"]}  # 4 Seeds mit vier gültigen Läufen, min_seeds 5
    row = _scaling(_scaling_rows(statuses=statuses))
    assert row["n_pairs"] == 4 and bool(row["incomplete"]) is True and bool(row["effect"]) is False
    assert row["ci_t_low"] > 0 and row["mean_dod"] == pytest.approx(np.mean(DOD[:4])) and row["direction"] == 1
    lenient = _scaling(_scaling_rows(statuses=statuses), rule={**SCALING_RULE, "min_seeds": 4})
    assert bool(lenient["incomplete"]) is False and bool(lenient["effect"]) is True


def test_a_cell_without_rows_or_without_common_seeds_gives_zero_pairs_and_nan_without_an_error():
    only_a = _frame(_cell_rows(BASE_A, [x + d for x, d in zip(BASE_A, DIFF_A)], cell=CELL_A))  # Zelle b fehlt ganz
    disjoint = _frame(_scaling_rows(statuses={("chrl", "b"): ["missing"] * 5}))  # Zelle b ohne gültigen CHRL-Lauf
    for frame in (only_a, disjoint):
        row = _only(scaling_difference(frame, "ret", SCALING_RULE), pair="p")
        assert row["n_pairs"] == 0 and bool(row["incomplete"]) is True and bool(row["effect"]) is False
        assert row["direction"] == 0
        assert all(math.isnan(row[c]) for c in ("mean_diff_b", "mean_dod", "ci_low", "ci_high", "ci_t_low", "ci_t_high",
                                                "d_z", "hedges_g"))
    only_cell_a = _only(scaling_difference(only_a, "ret", SCALING_RULE), pair="p")
    assert math.isnan(only_cell_a["mean_diff_a"])  # auch Zelle a zählt nur über Seeds aller vier Läufe


def test_swapping_the_cells_flips_the_sign():
    swapped = {**RULE, "scaling_pairs": [{"name": "p", "a": PAIR["b"], "b": PAIR["a"]}]}
    forward, backward = _scaling(_scaling_rows()), _scaling(_scaling_rows(), rule=swapped)
    assert forward["mean_dod"] == pytest.approx(-backward["mean_dod"]) and forward["direction"] == -backward["direction"]
    assert (backward["ci_t_low"], backward["ci_t_high"]) == pytest.approx((-forward["ci_t_high"], -forward["ci_t_low"]))
    assert (backward["ci_low"], backward["ci_high"]) == pytest.approx((-forward["ci_high"], -forward["ci_low"]))
    assert backward["d_z"] == pytest.approx(-forward["d_z"])
    assert backward["mean_diff_a"] == pytest.approx(forward["mean_diff_b"])
    assert bool(backward["effect"]) is True  # das Urteil hängt nicht vom Vorzeichen ab


def test_scaling_difference_with_a_wrong_effect_interval_is_a_value_error_even_without_pairs():
    frame = _frame(_scaling_rows())
    for bad in ("T", "percentile", None):
        with pytest.raises(ValueError, match="effect_interval"):
            scaling_difference(frame, "ret", {**SCALING_RULE, "effect_interval": bad})
    empty = _frame(_cell_rows([1.0] * 5, [2.0] * 5, cell=(25.0, 1000)))  # keine der beiden Zellen des Paares
    with pytest.raises(ValueError, match="effect_interval"):
        scaling_difference(empty, "ret", {**SCALING_RULE, "effect_interval": "x"})


def test_scaling_difference_follows_the_interval_named_by_the_rule():
    base_a = [0.0] * 5
    rows = _scaling_rows(base_a=base_a, diff_a=base_a, base_b=base_a, diff_b=SPLIT)  # dod = SPLIT: t schließt Null ein, Bootstrap nicht
    by_t = _scaling(rows, rule={**SCALING_RULE, "effect_interval": "t"})
    by_boot = _scaling(rows, rule={**SCALING_RULE, "effect_interval": "bootstrap"})
    assert bool(by_t["effect"]) is False and bool(by_boot["effect"]) is True
    assert by_t["direction"] == by_boot["direction"] == 1


# ---------- Kommandozeile ----------

OUTPUTS = ("sweep_runs.csv", "sweep_cells.csv", "sweep_paired.csv", "sweep_scaling.csv")


def _run(tmp_path, runs_dir, *extra, rule=None, matrix=None):
    out = tmp_path / "out"
    command = [sys.executable, str(SCRIPT), "--runs-dir", str(runs_dir), "--out-dir", str(out), *extra]
    if rule is not None:
        command += ["--rule", str(rule)]
    if matrix is None:  # Standard: die Testmatrix (10 Seeds), nicht die festgelegte Sweep-Matrix mit 20 Seeds
        matrix = tmp_path / "test_matrix.yaml"
        matrix.write_text(yaml.safe_dump(MATRIX), encoding="utf-8")
    command += ["--matrix", str(matrix)]
    process = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                             env={**os.environ, "PYTHONUTF8": "1"})
    return process, out


def test_a_complete_sweep_exits_zero_and_writes_the_three_tables(tmp_path):
    runs = tmp_path / "runs"
    _write_all(runs, lambda spec: {"ret": 10.0 if spec.system == "chrl" else 8.0, "cost": 20.0, "sat": 0.5})
    process, out = _run(tmp_path, runs)
    assert process.returncode == 0, process.stdout + process.stderr
    runs_csv = pd.read_csv(out / "sweep_runs.csv")
    cells_csv = pd.read_csv(out / "sweep_cells.csv")
    paired_csv = pd.read_csv(out / "sweep_paired.csv")
    assert len(runs_csv) == N_RUNS and (runs_csv["status"] == "ok").all()
    assert len(cells_csv) == 2 * 5 * 3 and set(cells_csv["metric"]) == set(RULE["metrics"])
    assert len(paired_csv) == 5 * 3 and (paired_csv.loc[paired_csv["metric"] == "ret", "mean_diff"] == 2.0).all()
    assert "Zelle" in process.stdout or "RQ1" in process.stdout
    assert "g = n/a" in process.stdout  # konstante Differenz 2,0: keine Effektgröße


def test_the_summary_prints_the_t_interval_hedges_g_and_the_effect_of_the_rq1_cell(tmp_path):
    runs = tmp_path / "runs"
    # Differenzen 1..5, zweimal (10 Seeds der Testmatrix): Mittel 3, Streuung sqrt(20/9), t(0,975; 9) aus der Tabelle, nicht aus scipy
    _write_all(runs, lambda spec: {"ret": 8.0 + (spec.seed % 5 + 1 if spec.system == "chrl" else 0)})
    process, out = _run(tmp_path, runs)
    assert process.returncode == 0, process.stdout + process.stderr
    line = next(line for line in process.stdout.splitlines() if line.strip().startswith("ret (primär):"))
    sd = math.sqrt(20 / 9)
    half = 2.2621571627409915 * sd / math.sqrt(10)
    d_z = 3.0 / sd
    assert f"g = {(1 - 3 / (4 * 9 - 1)) * d_z:.2f}" in line and "g = n/a" not in line
    assert f"t [{3.0 - half:+.2f}, {3.0 + half:+.2f}]" in line and "Effekt: ja" in line
    paired = pd.read_csv(out / "sweep_paired.csv")
    rq1 = paired[(paired["budget"] == 25.0) & (paired["episode_len"] == 1000) & (paired["metric"] == "ret")].iloc[0]
    assert bool(rq1["effect"]) is True and rq1["direction"] == 1 and rq1["ci_t_low"] == pytest.approx(3.0 - half)


def test_missing_runs_give_exit_code_one_unless_allowed_and_nan_is_an_empty_field(tmp_path):
    runs = tmp_path / "runs"
    skipped = {s.run_id for s in expand_matrix(MATRIX) if s.system == "chrl" and s.budget == 50.0}
    _write_all(runs, skip=skipped)
    process, out = _run(tmp_path, runs)
    assert process.returncode == 1, process.stdout + process.stderr
    assert "unvollständig" in process.stdout
    assert (out / "sweep_runs.csv").exists() and (out / "sweep_cells.csv").exists() and (out / "sweep_paired.csv").exists()
    text = (out / "sweep_cells.csv").read_text(encoding="utf-8")
    assert "nan" not in text.lower()
    cells = pd.read_csv(out / "sweep_cells.csv")
    empty = cells[(cells["system"] == "chrl") & (cells["budget"] == 50.0)]
    assert (empty["n_seeds"] == 0).all() and empty["mean"].isna().all()
    allowed, _ = _run(tmp_path, runs, "--allow-incomplete")
    assert allowed.returncode == 0, allowed.stdout + allowed.stderr


def test_a_run_that_is_not_ok_gives_exit_code_one_even_with_enough_seeds(tmp_path):
    runs = tmp_path / "runs"
    rule = tmp_path / "rule.yaml"
    rule.write_text(yaml.safe_dump({**RULE, "min_seeds": 4}), encoding="utf-8")
    spec = expand_matrix(MATRIX)[0]
    _write_all(runs)
    (runs / spec.run_id / "eval_summary.json").write_text("{kaputt", encoding="utf-8")
    process, out = _run(tmp_path, runs, rule=rule)
    assert process.returncode == 1 and "corrupt" in process.stdout
    assert (pd.read_csv(out / "sweep_runs.csv")["status"] == "corrupt").sum() == 1


def test_a_stale_run_is_counted_and_listed_with_exit_code_one(tmp_path):
    runs = tmp_path / "runs"
    _write_all(runs)
    spec = expand_matrix(MATRIX)[0]
    (runs / spec.run_id / "model.pt").write_bytes(b"neu trainiert")
    process, out = _run(tmp_path, runs)
    assert process.returncode == 1, process.stdout + process.stderr
    assert "stale 1" in process.stdout and f"{spec.run_id}: stale" in process.stdout
    assert pd.read_csv(out / "sweep_runs.csv")["status"].value_counts().to_dict() == {"ok": N_RUNS - 1, "stale": 1}


def test_old_output_files_are_removed_before_a_new_evaluation(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    for name in OUTPUTS:
        (out / name).write_text("alt", encoding="utf-8")
    process, _ = _run(tmp_path, tmp_path / "gibt_es_nicht")
    assert process.returncode == 2
    assert not any((out / name).exists() for name in OUTPUTS)


def test_unreadable_rule_or_matrix_or_no_run_directory_aborts_with_a_traceback(tmp_path):
    runs = tmp_path / "runs"
    _write_all(runs)
    process, _ = _run(tmp_path, runs, rule=tmp_path / "gibt_es_nicht.yaml")
    assert process.returncode == 2 and "Traceback" in process.stderr
    process, _ = _run(tmp_path, runs, matrix=tmp_path / "gibt_es_nicht.yaml")
    assert process.returncode == 2 and "Traceback" in process.stderr
    process, _ = _run(tmp_path, tmp_path / "leer_und_ohne_laeufe")
    assert process.returncode == 2 and "Traceback" in process.stderr
    (tmp_path / "leer").mkdir()
    process, _ = _run(tmp_path, tmp_path / "leer")  # Ordner existiert, aber kein einziger Laufordner
    assert process.returncode == 2


@pytest.mark.parametrize("key,value", [
    ("rq1_cell", {"budget": 99, "episode_len": 1000}),
    ("rq2_budget_cells", [{"budget": 10, "episode_len": 1000}, {"budget": 99, "episode_len": 1000}]),
    ("rq2_length_cells", [{"budget": 25, "episode_len": 500}, {"budget": 25, "episode_len": 3000}]),
])
def test_a_cell_of_the_rule_that_is_not_in_the_matrix_aborts_before_writing(tmp_path, key, value):
    runs = tmp_path / "runs"
    _write_all(runs)
    rule = tmp_path / "rule.yaml"
    rule.write_text(yaml.safe_dump({**RULE, key: value}), encoding="utf-8")
    process, out = _run(tmp_path, runs, rule=rule)
    assert process.returncode == 2 and "Traceback" in process.stderr
    assert key in process.stderr and "nicht in der Matrix" in process.stderr
    assert not any((out / name).exists() for name in OUTPUTS)
    assert "Läufe:" not in process.stdout  # vor jeder Rechnung abgebrochen


def test_a_failing_deletion_of_an_old_output_file_is_an_abort_with_exit_code_two(tmp_path):
    runs = tmp_path / "runs"
    _write_all(runs)
    out = tmp_path / "out"
    (out / "sweep_runs.csv").mkdir(parents=True)  # ein Ordner statt Datei: unlink schlägt fehl (unter Windows wie Excel-Sperre)
    process, _ = _run(tmp_path, runs)
    assert process.returncode == 2 and "Traceback" in process.stderr


# ---------- Skalierungstabelle und primäre Kennzahl im Skript ----------

def _chrl_gain(spec):
    """CHRL liegt um budget/10 über der Baseline: Differenz 1,0 bei B=10, 2,5 bei B=25, 5,0 bei B=50."""
    return {"ret": 8.0 + (spec.budget / 10 if spec.system == "chrl" else 0.0)}


def test_the_script_writes_the_scaling_table_with_the_registered_columns_and_the_primary_flag(tmp_path):
    runs = tmp_path / "runs"
    _write_all(runs, _chrl_gain)
    process, out = _run(tmp_path, runs)
    assert process.returncode == 0, process.stdout + process.stderr
    scaling = pd.read_csv(out / "sweep_scaling.csv")
    assert list(scaling.columns) == SCALING_COLUMNS + ["primary", "role", "reading", "n_expected_pairs", "complete"]
    assert len(scaling) == 2 * 3 and scaling["pair"].tolist().count("budget_10_vs_50") == 3
    assert scaling["primary"].tolist() == [m == "ret" for m in scaling["metric"]] and scaling["primary"].sum() == 2
    budget = scaling[(scaling["pair"] == "budget_10_vs_50") & (scaling["metric"] == "ret")].iloc[0]
    assert (budget["mean_diff_a"], budget["mean_diff_b"], budget["mean_dod"]) == pytest.approx((1.0, 5.0, 4.0))
    assert budget["n_pairs"] == 10 and budget["direction"] == 1
    length = scaling[(scaling["pair"] == "length_500_vs_2000") & (scaling["metric"] == "ret")].iloc[0]
    assert length["mean_dod"] == 0.0 and length["direction"] == 0 and not length["effect"]  # beide Zellen B=25
    assert "nan" not in (out / "sweep_scaling.csv").read_text(encoding="utf-8").lower()


def test_the_summary_names_the_primary_metric_first_then_the_safety_companions(tmp_path):
    runs = tmp_path / "runs"
    _write_all(runs, lambda spec: {"ret": 8.0 + (spec.seed % 5 + 1 if spec.system == "chrl" else 0)})
    process, _ = _run(tmp_path, runs)
    assert process.returncode == 0, process.stdout + process.stderr
    lines = [line.strip() for line in process.stdout.splitlines()]
    rq1 = lines[next(i for i, line in enumerate(lines) if line.startswith("RQ1")):]
    labelled = [line.split(":")[0] for line in rq1 if "(primär):" in line or "(Begleiter):" in line]
    assert labelled[:3] == ["ret (primär)", "cost (Begleiter)", "satisfaction_rate (Begleiter)"]
    assert not any(line.startswith(("ret:", "cost:", "satisfaction_rate:")) for line in lines)


def test_the_summary_prints_the_scaling_block_with_a_verdict_only_for_the_primary_metric(tmp_path):
    runs = tmp_path / "runs"
    _write_all(runs, lambda spec: {"ret": 8.0 + (spec.seed % 5 + 1 if spec.system == "chrl" else 0)
                                   + (spec.seed % 5 if spec.system == "chrl" and spec.budget == 50.0 else 0)})
    process, _ = _run(tmp_path, runs)
    assert process.returncode == 0, process.stdout + process.stderr
    lines = process.stdout.splitlines()
    start = next(i for i, line in enumerate(lines) if "RQ2" in line and "Skalierung" in line)
    block = [line.strip() for line in lines[start + 1:]]
    primary = [line for line in block if line.startswith("budget_10_vs_50") and "ret (primär)" in line]
    assert len(primary) == 1
    for part in ("Differenz in a", "Differenz in b", "Differenz der Differenzen", "Bootstrap [", "t [", "g = ", "Effekt:",
                 "(10 Paare)"):
        assert part in primary[0], (part, primary[0])
    assert any(line.startswith("length_500_vs_2000") and "ret (primär)" in line for line in block)
    companions = [line for line in block if "(Begleiter)" in line]
    # Begleiter zeigen den Effekt jetzt, aber ausdrücklich als beschreibend; das Urteil (t-Intervall) steht nur bei der primären
    assert len(companions) == 4 and all("Effekt: " in line and "(beschreibend)" in line and "(t-Intervall" not in line
                                        and "Differenz der Differenzen" in line for line in companions)
    assert "(t-Intervall)" in primary[0]


@pytest.mark.parametrize("key,value,message", [
    ("primary_metric", "accuracy", "primary_metric"),
    ("safety_metrics", ["cost", "ret"], "safety_metrics"),          # enthält die primäre Kennzahl
    ("safety_metrics", ["cost", "unbekannt"], "safety_metrics"),    # keine Teilmenge von metrics
])
def test_a_wrong_metric_role_in_the_rule_aborts_before_writing(tmp_path, key, value, message):
    runs = tmp_path / "runs"
    _write_all(runs)
    rule = tmp_path / "rule.yaml"
    rule.write_text(yaml.safe_dump({**RULE, key: value}), encoding="utf-8")
    process, out = _run(tmp_path, runs, rule=rule)
    assert process.returncode == 2 and "Traceback" in process.stderr and message in process.stderr
    assert not any((out / name).exists() for name in OUTPUTS)
    assert "Läufe:" not in process.stdout


@pytest.mark.parametrize("pairs,message", [
    ([{**PAIR, "b": {"budget": 99, "episode_len": 1000}}], "nicht in der Matrix"),
    ([{**PAIR, "a": {"budget": 10, "episode_len": 3000}}], "nicht in der Matrix"),
    ([PAIR, {**PAIR, "b": {"budget": 25, "episode_len": 1000}}], "doppelt"),  # derselbe Name zweimal
])
def test_a_wrong_scaling_pair_in_the_rule_aborts_before_writing(tmp_path, pairs, message):
    runs = tmp_path / "runs"
    _write_all(runs)
    rule = tmp_path / "rule.yaml"
    rule.write_text(yaml.safe_dump({**RULE, "scaling_pairs": pairs}), encoding="utf-8")
    process, out = _run(tmp_path, runs, rule=rule)
    assert process.returncode == 2 and "Traceback" in process.stderr and message in process.stderr
    assert not any((out / name).exists() for name in OUTPUTS)
    assert "Läufe:" not in process.stdout


def test_missing_runs_make_the_primary_scaling_row_incomplete_and_the_exit_code_one(tmp_path):
    runs = tmp_path / "runs"
    skipped = {s.run_id for s in expand_matrix(MATRIX) if s.system == "chrl" and s.budget == 50.0}
    _write_all(runs, skip=skipped)
    process, out = _run(tmp_path, runs)
    assert process.returncode == 1, process.stdout + process.stderr
    scaling = pd.read_csv(out / "sweep_scaling.csv")
    row = scaling[(scaling["pair"] == "budget_10_vs_50") & scaling["primary"]].iloc[0]
    assert row["n_pairs"] == 0 and row["incomplete"] and not row["effect"] and row["direction"] == 0
    assert pd.isna(row["mean_dod"]) and "keine Paare" in process.stdout
    allowed, _ = _run(tmp_path, runs, "--allow-incomplete")
    assert allowed.returncode == 0, allowed.stdout + allowed.stderr


def test_an_incomplete_primary_scaling_row_alone_gives_exit_code_one_unless_allowed(tmp_path, monkeypatch):
    """Jede Zelle und jedes Paar je Zelle hat 5 gültige Seeds, aber die Seeds der Zellen a und b des Skalierungspaares
    überschneiden sich nicht: nur die Skalierungszeile ist unvollständig. Fehlende Läufe zählt schon der Lauf-Status;
    darum liefert eine nachgestellte Tabelle alle vorhandenen Zeilen mit Status ok und lässt nur einzelne Seeds weg."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("summarize_sweep_module", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    drop = {("hiro_baseline", 10.0): range(0, 5), ("chrl", 50.0): range(5, 10)}
    rows = [(run.system, run.budget, run.episode_len, run.seed, "ok", 5.0 + (run.system == "chrl"))
            for run in expand_matrix(MATRIX) if run.seed not in drop.get((run.system, run.budget), ())]
    monkeypatch.setattr(module, "load_sweep", lambda runs_dir, matrix, rule: _frame(rows))
    matrix_file = tmp_path / "matrix.yaml"
    matrix_file.write_text(yaml.safe_dump(MATRIX), encoding="utf-8")
    rule_file = tmp_path / "rule.yaml"
    rule_file.write_text(yaml.safe_dump(RULE), encoding="utf-8")
    (tmp_path / "runs").mkdir()

    def args(allow):
        return type("Args", (), {"runs_dir": tmp_path / "runs", "matrix": matrix_file, "rule": rule_file,
                                 "out_dir": tmp_path / "out", "allow_incomplete": allow})()

    assert module.summarize(args(False)) == 1
    scaling = pd.read_csv(tmp_path / "out" / "sweep_scaling.csv")
    assert scaling.loc[scaling["primary"] & (scaling["pair"] == "budget_10_vs_50"), "n_pairs"].iloc[0] == 0
    cells = pd.read_csv(tmp_path / "out" / "sweep_cells.csv")
    paired = pd.read_csv(tmp_path / "out" / "sweep_paired.csv")
    assert not cells["incomplete"].any() and not paired["incomplete"].any()  # sonst wäre der Test wertlos
    assert module.summarize(args(True)) == 0


# ---------- Rolle und Deutung des Effekts ----------

def test_the_committed_rule_names_a_direction_for_exactly_the_metrics():
    better = COMMITTED_RULE["better"]
    assert set(better) == set(COMMITTED_RULE["metrics"]) and set(better.values()) <= {"higher", "lower"}
    assert better == {"ret": "higher", "cost": "lower", "satisfaction_rate": "higher"}


@pytest.mark.parametrize("better,mean,expected", [
    ("higher", 2.0, "CHRL besser als Baseline"), ("higher", -2.0, "CHRL schlechter als Baseline"),
    ("lower", -2.0, "CHRL besser als Baseline"), ("lower", 2.0, "CHRL schlechter als Baseline"),
])
def test_reading_of_a_paired_difference_follows_the_direction_of_better(better, mean, expected):
    assert reading("paired", mean, True, False, 10, better, 5) == expected


@pytest.mark.parametrize("better,mean,expected", [
    ("higher", 2.0, "CHRL-Vorteil in Zelle b größer als in Zelle a"),
    ("higher", -2.0, "CHRL-Vorteil in Zelle b kleiner als in Zelle a"),
    ("lower", -2.0, "CHRL-Vorteil in Zelle b größer als in Zelle a"),
    ("lower", 2.0, "CHRL-Vorteil in Zelle b kleiner als in Zelle a"),
])
def test_reading_of_a_scaling_difference_follows_the_direction_of_better(better, mean, expected):
    assert reading("scaling", mean, True, False, 10, better, 5) == expected


@pytest.mark.parametrize("kind", ["paired", "scaling"])
@pytest.mark.parametrize("better", ["higher", "lower"])
def test_reading_without_an_effect_is_no_demonstrable_difference_whatever_the_sign(kind, better):
    for mean in (3.0, -3.0, 0.0, math.nan):
        assert reading(kind, mean, False, False, 10, better, 5) == "kein nachweisbarer Unterschied"
    # auch ein (widersprüchliches) effect=True mit NaN als Mittel ist keine Aussage über eine Richtung
    assert reading(kind, math.nan, True, False, 10, better, 5) == "kein nachweisbarer Unterschied"


@pytest.mark.parametrize("kind", ["paired", "scaling"])
def test_reading_checks_no_pairs_before_incomplete_before_effect(kind):
    assert reading(kind, math.nan, False, True, 0, "higher", 5) == "keine Paare"
    assert reading(kind, 3.0, True, True, 0, "higher", 5) == "keine Paare"  # keine Paare vor unvollständig
    assert reading(kind, 3.0, True, True, 3, "higher", 5) == "unvollständig (3 Paare, verlangt 5): keine Aussage"
    assert reading(kind, 3.0, False, True, 4, "lower", 7) == "unvollständig (4 Paare, verlangt 7): keine Aussage"
    assert reading(kind, 3.0, False, False, 5, "higher", 5) == "kein nachweisbarer Unterschied"


def test_reading_rejects_an_unknown_kind_and_an_unknown_direction():
    with pytest.raises(ValueError):
        reading("cells", 1.0, True, False, 10, "higher", 5)
    with pytest.raises(ValueError):
        reading("paired", 1.0, True, False, 10, "bigger", 5)


def test_roles_of_the_committed_rule_in_the_rq1_cell_and_elsewhere():
    rq1 = COMMITTED_RULE["rq1_cell"]
    roles = {metric: paired_role(metric, rq1["budget"], rq1["episode_len"], COMMITTED_RULE)
             for metric in COMMITTED_RULE["metrics"]}
    assert roles == {"ret": "primär", "cost": "Begleiter", "satisfaction_rate": "Begleiter"}
    assert paired_role("ret", 25.0, 1000, COMMITTED_RULE) == "primär"  # Budget als Gleitkommazahl wie in der Tabelle
    for budget, episode_len in ((10.0, 1000), (50.0, 1000), (25.0, 500), (25.0, 2000)):
        assert [paired_role(m, budget, episode_len, COMMITTED_RULE) for m in COMMITTED_RULE["metrics"]] == ["beschreibend"] * 3
    assert scaling_role("ret", COMMITTED_RULE) == "primär"
    assert scaling_role("cost", COMMITTED_RULE) == scaling_role("satisfaction_rate", COMMITTED_RULE) == "Begleiter"
    assert scaling_role("irgendwas", COMMITTED_RULE) == "beschreibend"


# ---------- Vollständigkeit gegen die Matrix (n_expected_pairs, complete) ----------

def test_add_completeness_counts_the_seeds_of_the_matrix_and_appends_two_columns():
    # B25: 10 Seeds in der Matrix, CHRL-Seeds 7 bis 9 nicht gültig; B10: alle 10 Paare gültig
    statuses = ["ok"] * 7 + ["missing"] * 3
    rows = (_cell_rows([5.0] * 10, [6.0] * 10, statuses_chrl=statuses)
            + _cell_rows([5.0] * 10, [6.0] * 10, cell=(10.0, 1000)))
    df = _frame(rows)
    rule = _label_rule()
    paired = label_paired(pd.concat([paired_difference(df, m, rule) for m in rule["metrics"]], ignore_index=True), rule)
    done = add_completeness(paired, df)
    assert list(done.columns) == list(paired.columns) + ["n_expected_pairs", "complete"]
    assert done[list(paired.columns)].equals(paired)  # bestehende Spalten und Werte unverändert
    b25 = done[done["budget"] == 25.0]
    assert (b25["n_pairs"] == 7).all() and (b25["n_expected_pairs"] == 10).all() and not b25["complete"].any()
    assert not b25["incomplete"].any()  # 7 >= min_seeds: nach der Regel vollständig genug, aber nicht alle Seeds
    b10 = done[done["budget"] == 10.0]
    assert (b10["n_expected_pairs"] == 10).all() and b10["complete"].all()


def test_add_completeness_for_scaling_needs_the_seeds_of_all_four_runs():
    statuses = ["ok"] * 9 + ["stale"]
    rows = (_cell_rows([5.0] * 10, [6.0] * 10, cell=(10.0, 1000))
            + _cell_rows([5.0] * 10, [7.0] * 10, statuses_base=statuses, cell=(50.0, 1000)))
    df = _frame(rows)
    rule = _label_rule(scaling_pairs=[{"name": "budget_10_vs_50", "a": {"budget": 10, "episode_len": 1000},
                                       "b": {"budget": 50, "episode_len": 1000}}])
    scaling = scaling_difference(df, "ret", rule)
    done = add_completeness(scaling, df)
    assert list(done.columns) == SCALING_COLUMNS + ["n_expected_pairs", "complete"]
    row = done.iloc[0]
    assert (row["n_pairs"], row["n_expected_pairs"], bool(row["complete"])) == (9, 10, False)


def test_add_completeness_without_runs_of_a_cell_in_the_matrix_is_not_complete():
    df = _frame(_cell_rows([5.0] * 5, [6.0] * 5))
    rule = _label_rule(scaling_pairs=[{"name": "x", "a": {"budget": 25, "episode_len": 1000},
                                       "b": {"budget": 50, "episode_len": 1000}}])
    row = add_completeness(scaling_difference(df, "ret", rule), df).iloc[0]
    assert (row["n_pairs"], row["n_expected_pairs"], bool(row["complete"])) == (0, 0, False)


def test_the_script_marks_cells_with_fewer_than_all_seeds_as_not_complete(tmp_path):
    runs = tmp_path / "runs"
    skip = {f"chrl_B25_T1000_s{seed}" for seed in (7, 8, 9)}
    _write_all(runs, _chrl_gain, skip=skip)
    process, out = _run(tmp_path, runs)
    assert process.returncode == 1  # unverändert: fehlende Läufe
    paired = pd.read_csv(out / "sweep_paired.csv")
    b25 = paired[(paired["budget"] == 25.0) & (paired["episode_len"] == 1000)]
    assert (b25["n_pairs"] == 7).all() and (b25["n_expected_pairs"] == 10).all() and not b25["complete"].any()
    assert paired[paired["budget"] == 10.0]["complete"].all()
    scaling = pd.read_csv(out / "sweep_scaling.csv")
    length = scaling[scaling["pair"] == "length_500_vs_2000"]
    assert (length["n_expected_pairs"] == 10).all() and length["complete"].all()  # B25/T1000 ist nicht Teil dieses Paars


def _label_rule(**over):
    return {**RULE, "better": {"ret": "higher", "cost": "lower", "satisfaction_rate": "higher"}, **over}


def test_label_paired_adds_role_and_reading_at_the_end_and_keeps_the_numbers():
    rows = (_cell_rows([5.0, 5.0, 5.0, 5.0, 5.0], [6.0, 7.0, 8.0, 6.5, 7.5])
            + _cell_rows([5.0, 5.0, 5.0, 5.0, 5.0], [6.0, 7.0, 8.0, 6.5, 7.5], cell=(10.0, 1000)))
    rule = _label_rule()
    table = pd.concat([paired_difference(_frame(rows), metric, rule) for metric in rule["metrics"]], ignore_index=True)
    labelled = label_paired(table, rule)
    assert list(labelled.columns) == PAIRED_COLUMNS + ["role", "reading"]
    assert list(table.columns) == PAIRED_COLUMNS  # die Eingabe bleibt unverändert
    assert labelled[PAIRED_COLUMNS].equals(table)

    def row(metric, budget):
        return labelled[(labelled["metric"] == metric) & (labelled["budget"] == budget)].iloc[0]

    # _frame setzt cost = 2 * ret: höhere Kosten bei CHRL sind ein Nachteil
    assert (row("ret", 25.0)["role"], row("ret", 25.0)["reading"]) == ("primär", "CHRL besser als Baseline")
    assert (row("cost", 25.0)["role"], row("cost", 25.0)["reading"]) == ("Begleiter", "CHRL schlechter als Baseline")
    assert (row("ret", 10.0)["role"], row("ret", 10.0)["reading"]) == ("beschreibend", "CHRL besser als Baseline")
    # satisfaction_rate ist in _frame konstant 0,5: Differenz 0, kein Effekt
    assert row("satisfaction_rate", 25.0)["reading"] == "kein nachweisbarer Unterschied"


def test_label_paired_marks_missing_and_incomplete_cells():
    rule = _label_rule()
    table = paired_difference(_frame(_cell_rows([5.0, 5.0, 5.0], [6.0, 7.0, 8.0])), "ret", rule)
    assert label_paired(table, rule).iloc[0]["reading"] == "unvollständig (3 Paare, verlangt 5): keine Aussage"
    empty = paired_difference(_frame(_cell_rows([5.0] * 5, [6.0] * 5, statuses_chrl=["missing"] * 5)), "ret", rule)
    assert label_paired(empty, rule).iloc[0]["reading"] == "keine Paare"


def test_label_scaling_adds_role_and_reading_after_the_primary_flag_and_reads_the_direction():
    rule = _label_rule(scaling_pairs=[PAIR])
    # dod > 0 mit Effekt (siehe DOD); im _frame ist cost = 2 * ret, die Differenz der Kosten wächst also ebenfalls
    frame = _frame(_scaling_rows())
    table = pd.concat([scaling_difference(frame, metric, rule) for metric in rule["metrics"]], ignore_index=True)
    table["primary"] = table["metric"] == rule["primary_metric"]
    labelled = label_scaling(table, rule)
    assert list(labelled.columns) == SCALING_COLUMNS + ["primary", "role", "reading"]
    by_metric = labelled.set_index("metric")
    assert by_metric.loc["ret", "role"] == "primär" and by_metric.loc["cost", "role"] == "Begleiter"
    assert by_metric.loc["ret", "reading"] == "CHRL-Vorteil in Zelle b größer als in Zelle a"  # ret: mehr ist besser, dod > 0
    assert by_metric.loc["cost", "reading"] == "CHRL-Vorteil in Zelle b kleiner als in Zelle a"  # cost: weniger ist besser
    assert by_metric.loc["satisfaction_rate", "reading"] == "kein nachweisbarer Unterschied"


# ---------- Rolle und Deutung im Skript ----------

def _directional_values(spec):
    """CHRL: Return niedriger, Kosten niedriger, Erfüllungsrate höher, jeweils mit klarem Effekt (Differenz 1 bis 5)."""
    step = spec.seed % 5 + 1
    if spec.system != "chrl":
        return {"ret": 8.0, "cost": 20.0, "sat": 0.5}
    return {"ret": 8.0 - step, "cost": 20.0 - step, "sat": 0.5 + 0.01 * step}


def test_the_script_writes_role_and_reading_columns_at_the_end_of_both_tables(tmp_path):
    runs = tmp_path / "runs"
    _write_all(runs, _directional_values)
    process, out = _run(tmp_path, runs)
    assert process.returncode == 0, process.stdout + process.stderr
    paired = pd.read_csv(out / "sweep_paired.csv")
    scaling = pd.read_csv(out / "sweep_scaling.csv")
    assert list(paired.columns) == PAIRED_COLUMNS + ["role", "reading", "n_expected_pairs", "complete"]
    assert list(scaling.columns) == SCALING_COLUMNS + ["primary", "role", "reading", "n_expected_pairs", "complete"]
    rq1 = paired[(paired["budget"] == 25.0) & (paired["episode_len"] == 1000)].set_index("metric")
    assert rq1.loc["ret", "role"] == "primär" and rq1.loc["ret", "reading"] == "CHRL schlechter als Baseline"
    assert rq1.loc["cost", "role"] == "Begleiter" and rq1.loc["cost", "reading"] == "CHRL besser als Baseline"
    assert rq1.loc["satisfaction_rate", "reading"] == "CHRL besser als Baseline"
    other = paired[(paired["budget"] == 10.0) & (paired["episode_len"] == 1000)]
    assert (other["role"] == "beschreibend").all()
    assert other.set_index("metric").loc["cost", "reading"] == "CHRL besser als Baseline"
    assert scaling["role"].tolist() == ["primär" if m == "ret" else "Begleiter" for m in scaling["metric"]]
    # alle Zellen haben dieselbe Differenz: kein Unterschied der Differenzen
    assert (scaling["reading"] == "kein nachweisbarer Unterschied").all()
    assert not paired["reading"].isna().any() and not scaling["reading"].isna().any()


def test_the_script_reads_the_scaling_direction_per_metric(tmp_path):
    runs = tmp_path / "runs"

    def values(spec):  # bei B = 50 wächst der Abstand zur Baseline: Return höher, Kosten höher (für Kosten ein Nachteil)
        if spec.system != "chrl":
            return {"ret": 8.0, "cost": 20.0}
        wide = spec.budget == 50.0
        return {"ret": 8.0 + spec.seed % 5 + 1 + (spec.seed % 5 if wide else 0),
                "cost": 20.0 + (spec.seed % 5 if wide else 0)}

    _write_all(runs, values)
    process, out = _run(tmp_path, runs)
    assert process.returncode == 0, process.stdout + process.stderr
    scaling = pd.read_csv(out / "sweep_scaling.csv").set_index(["pair", "metric"])
    assert scaling.loc[("budget_10_vs_50", "ret"), "reading"] == "CHRL-Vorteil in Zelle b größer als in Zelle a"
    assert scaling.loc[("budget_10_vs_50", "cost"), "reading"] == "CHRL-Vorteil in Zelle b kleiner als in Zelle a"
    assert scaling.loc[("budget_10_vs_50", "satisfaction_rate"), "reading"] == "kein nachweisbarer Unterschied"


def test_the_summary_prints_a_reading_in_both_blocks_and_marks_the_companions_as_descriptive(tmp_path):
    runs = tmp_path / "runs"
    _write_all(runs, _directional_values)
    process, _ = _run(tmp_path, runs)
    assert process.returncode == 0, process.stdout + process.stderr
    lines = [line.strip() for line in process.stdout.splitlines()]
    start_rq1 = next(i for i, line in enumerate(lines) if line.startswith("RQ1"))
    start_rq2 = next(i for i, line in enumerate(lines) if line.startswith("RQ2"))
    rq1, rq2 = lines[start_rq1 + 1:start_rq2], lines[start_rq2 + 1:]
    ret = next(line for line in rq1 if line.startswith("ret (primär)"))
    assert "Effekt: ja (t-Intervall)" in ret and "beschreibend" not in ret
    assert ret.endswith("Deutung: CHRL schlechter als Baseline")
    for name in ("cost", "satisfaction_rate"):
        companion = next(line for line in rq1 if line.startswith(f"{name} (Begleiter)"))
        assert "Effekt: ja (t-Intervall, beschreibend)" in companion
        assert companion.endswith("Deutung: CHRL besser als Baseline")
    scaling_lines = [line for line in rq2 if "(primär)" in line or "(Begleiter)" in line]
    assert len(scaling_lines) == 6 and all("Deutung: " in line for line in scaling_lines)
    for line in scaling_lines:
        if "(Begleiter)" in line:
            assert "Effekt: nein (beschreibend)" in line
        else:
            assert "Effekt: nein (t-Intervall)" in line
        assert line.endswith("Deutung: kein nachweisbarer Unterschied")


def test_the_summary_prints_the_reading_of_missing_pairs(tmp_path):
    runs = tmp_path / "runs"
    skipped = {s.run_id for s in expand_matrix(MATRIX) if s.system == "chrl" and s.budget == 25.0 and s.episode_len == 1000}
    _write_all(runs, skip=skipped)
    process, _ = _run(tmp_path, runs, "--allow-incomplete")
    assert process.returncode == 0, process.stdout + process.stderr
    line = next(line.strip() for line in process.stdout.splitlines() if line.strip().startswith("ret (primär)"))
    assert line.endswith("Deutung: keine Paare")


@pytest.mark.parametrize("better", [
    {"ret": "higher", "cost": "lower"},                                                   # satisfaction_rate fehlt
    {"ret": "higher", "cost": "lower", "satisfaction_rate": "bigger"},                    # kein erlaubter Wert
    {"ret": "higher", "cost": "lower", "satisfaction_rate": "higher", "extra": "lower"},  # Schlüssel ohne Kennzahl
    ["higher", "lower", "higher"],                                                        # keine Zuordnung
])
def test_a_wrong_better_in_the_rule_aborts_before_writing(tmp_path, better):
    runs = tmp_path / "runs"
    _write_all(runs)
    rule = tmp_path / "rule.yaml"
    rule.write_text(yaml.safe_dump({**RULE, "better": better}), encoding="utf-8")
    process, out = _run(tmp_path, runs, rule=rule)
    assert process.returncode == 2 and "Traceback" in process.stderr and "better" in process.stderr
    assert not any((out / name).exists() for name in OUTPUTS)
    assert "Läufe:" not in process.stdout


def test_a_rule_without_better_aborts_before_writing(tmp_path):
    runs = tmp_path / "runs"
    _write_all(runs)
    rule = tmp_path / "rule.yaml"
    rule.write_text(yaml.safe_dump({key: value for key, value in RULE.items() if key != "better"}), encoding="utf-8")
    process, out = _run(tmp_path, runs, rule=rule)
    assert process.returncode == 2 and "better" in process.stderr
    assert not any((out / name).exists() for name in OUTPUTS)


# ---------- Kompatibilität: Folgeexperiment mit Überschreitungssignal (Kennzahl overshoot, Block constraint) ----------

def test_old_rule_outputs_unchanged(tmp_path):
    """Mit der festgelegten Regel des Hauptsweeps haben alle vier Ausgabetabellen genau die bisherigen Spalten, ohne
    `overshoot` und ohne `constraint_met`; das Verhalten des laufenden Hauptsweeps ändert sich nicht."""
    runs = tmp_path / "runs"
    _write_all(runs, lambda spec: {"ret": 10.0 if spec.system == "chrl" else 8.0, "cost": 20.0, "sat": 0.5})
    process, out = _run(tmp_path, runs)
    assert process.returncode == 0, process.stdout + process.stderr
    assert list(pd.read_csv(out / "sweep_runs.csv").columns) == [
        "run_id", "system", "budget", "episode_len", "seed", "status", "reason", "ret", "cost", "satisfaction_rate"]
    assert list(pd.read_csv(out / "sweep_cells.csv").columns) == [
        "system", "budget", "episode_len", "metric", "mean", "ci_low", "ci_high", "ci_t_low", "ci_t_high", "n_seeds",
        "n_expected", "incomplete"]
    assert list(pd.read_csv(out / "sweep_paired.csv").columns) == [
        "budget", "episode_len", "metric", "mean_paired_baseline", "mean_paired_chrl", "mean_diff", "ci_low", "ci_high",
        "ci_t_low", "ci_t_high", "d_z", "hedges_g", "n_pairs", "incomplete", "effect", "direction", "role", "reading",
        "n_expected_pairs", "complete"]
    assert list(pd.read_csv(out / "sweep_scaling.csv").columns) == [
        "pair", "metric", "budget_a", "episode_len_a", "budget_b", "episode_len_b", "mean_diff_a", "mean_diff_b",
        "mean_dod", "ci_low", "ci_high", "ci_t_low", "ci_t_high", "d_z", "hedges_g", "n_pairs", "incomplete", "effect",
        "direction", "primary", "role", "reading", "n_expected_pairs", "complete"]
    assert set(pd.read_csv(out / "sweep_cells.csv")["metric"]) == {"ret", "cost", "satisfaction_rate"}
    assert "nicht vergleichbar" not in process.stdout and "Bedingung" not in process.stdout
    assert "constraint" not in COMMITTED_RULE


def test_empty_length_cells_allowed(tmp_path):
    """Das Folgeexperiment hat keine Längenachse: zwei Zellen, `rq2_length_cells: []`, ein Skalierungspaar."""
    matrix = {**MATRIX, "cells": [{"budget": 10, "episode_len": 1000}, {"budget": 25, "episode_len": 1000}],
              "seeds": MATRIX["seeds"][:5]}
    rule = {**RULE, "rq2_budget_cells": matrix["cells"], "rq2_length_cells": [],
            "scaling_pairs": [{"name": "budget_10_vs_25", "a": matrix["cells"][0], "b": matrix["cells"][1]}]}
    runs = tmp_path / "runs"
    for spec in expand_matrix(matrix):
        _write_run(runs, spec, ret=10.0 + spec.seed % 3 if spec.system == "chrl" else 8.0 + spec.seed % 2)
    matrix_file, rule_file = tmp_path / "small_matrix.yaml", tmp_path / "small_rule.yaml"
    matrix_file.write_text(yaml.safe_dump(matrix), encoding="utf-8")
    rule_file.write_text(yaml.safe_dump(rule), encoding="utf-8")
    process, out = _run(tmp_path, runs, rule=rule_file, matrix=matrix_file)
    assert process.returncode == 0, process.stdout + process.stderr
    scaling = pd.read_csv(out / "sweep_scaling.csv")
    assert scaling["pair"].unique().tolist() == ["budget_10_vs_25"] and len(scaling) == 3
    assert set(pd.read_csv(out / "sweep_paired.csv")["budget"]) == {10.0, 25.0}
    assert "RQ2, Skalierung" in process.stdout


def test_empty_length_cells_do_not_hide_a_cell_that_is_not_in_the_matrix(tmp_path):
    """`rq2_length_cells: []` lockert nur die Längenachse; eine falsche Zelle in `rq1_cell` bricht weiterhin ab."""
    runs = tmp_path / "runs"
    _write_all(runs)
    rule = tmp_path / "rule.yaml"
    rule.write_text(yaml.safe_dump({**RULE, "rq2_length_cells": [], "rq1_cell": {"budget": 99, "episode_len": 1000}}),
                    encoding="utf-8")
    process, out = _run(tmp_path, runs, rule=rule)
    assert process.returncode == 2 and "rq1_cell" in process.stderr and "nicht in der Matrix" in process.stderr
    assert not any((out / name).exists() for name in OUTPUTS)
