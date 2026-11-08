import argparse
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

from chrl.launch.matrix import expand_matrix

REPO = Path(__file__).resolve().parents[1]
SWEEP_STEPS = yaml.safe_load((REPO / "configs" / "sweep_analysis.yaml").read_text(encoding="utf-8"))["steps"]
SCRIPT = REPO / "scripts" / "analyze_rq3.py"
RULE = yaml.safe_load((REPO / "configs" / "rq3_rule.yaml").read_text(encoding="utf-8"))
CELL = "B25_T1000"
SEEDS = [0, 1, 2, 3, 4]
GOAL_SCALE = 0.75
DRAINS = list(np.linspace(0.0, 1.2, 12))  # Verbrauch je Episode: b_frac(d) = 1 - u * d / D, die Episode mit u = 0 bleibt bei 1
N_DECISIONS = 40
NOT_CONFIRMED = "nicht gegen das Exposé bestätigt"
OUTPUTS = ["rq3_bins.csv", "rq3_comparison.json", "rq3_density.csv", "rq3_trends.csv"]
FIGURES = [f"rq3_clearance_{CELL}.png", f"rq3_density_{CELL}.png"]


# ---------- Hilfen ----------

def matrix(cells=((25, 1000),)):
    return {"systems": ["hiro_baseline", "chrl"], "cells": [{"budget": b, "episode_len": t} for b, t in cells], "seeds": SEEDS}


def decisions_table(system, seed, drains=DRAINS, n_decisions=N_DECISIONS, budget=25.0, goal_scale=GOAL_SCALE):
    """Entscheidungstabelle mit bekannter Abhängigkeit: CHRL hat einen Abstand, der mit fallendem Budget wächst (Trend -1),
    die Baseline einen, der mit fallendem Budget schrumpft (Trend +1). Dazu kleines Rauschen je Lauf."""
    rng = np.random.default_rng(seed + (100 if system == "chrl" else 0))
    sign = -1.0 if system == "chrl" else 1.0
    goal = (-0.5, 0.5) if system == "hiro_baseline" else (0.5, -0.5)  # absolute Offsets, goal_scale 0,75: Feld (16, 3) bzw. (3, 16) bei 20 Feldern je Achse
    rows = []
    for episode, drain in enumerate(drains):
        for decision in range(n_decisions):
            b_frac = 1.0 - drain * decision / n_decisions
            noise = float(rng.normal(0.0, 0.0001))
            rows.append({
                "episode": episode, "decision": decision, "step": decision * 25, "b_t": b_frac * budget, "b_frac": b_frac,
                "pos_x": 0.1 * decision, "pos_y": 0.0, "heading": 0.0, "goal_dx": goal[0], "goal_dy": goal[1],
                "goal_x": 0.0, "goal_y": 0.0, "clear_goal": 2.0 + sign * b_frac + noise,
                "clear_agent": 0.8 + 0.01 * decision, "segment_cost": 0.0})
    return pd.DataFrame(rows)


def summary(spec, goal_scale=GOAL_SCALE, **over):
    return {"mean_return": 5.0, "mean_cost": 20.0, "satisfaction_rate": 0.5, "n_episodes": 100, "seed_base": 1_000_000,
            "k": 25, "goal_scale": goal_scale, "use_budget": spec.system == "chrl", "model_total_steps": SWEEP_STEPS,
            "model_sha256": "ab", "episode_len": spec.episode_len, "budget": spec.budget, "env_id": "SafetyPointGoal1-v0",
            "eval_version": 1, "config_hash": "c0ffee", "hiro_config_hash": "beef01", "git_commit": "0123abc",
            "git_dirty": False, "algo": spec.system, **over}


def _fingerprint(path: Path, prefix: str) -> dict:
    data = path.read_bytes()
    return {f"{prefix}_rows": len(pd.read_csv(path)), f"{prefix}_sha256": hashlib.sha256(data).hexdigest()}


def write_sweep(root: Path, mat=None, drains=None, skip=(), summary_over=None, table_over=None):
    """Alle Läufe der Matrix als fertige, bewertete Läufe (`model.pt`, `summary.json`, beide Tabellen, `eval_summary.json`
    mit echten Zeilenzahlen und SHA-256). `drains(spec)` ersetzt den Verbrauch je Episode, `skip` sind run_ids ohne Ordner,
    `summary_over(spec)` und `table_over(spec, table)` verändern Bewertung bzw. Entscheidungstabelle eines Laufs."""
    for spec in expand_matrix(mat or matrix()):
        if spec.run_id in skip:
            continue
        run = root / spec.run_id
        run.mkdir(parents=True, exist_ok=True)
        model = f"Modell {spec.run_id}".encode("utf-8")
        (run / "model.pt").write_bytes(model)
        n_decisions = spec.episode_len // 25
        table = decisions_table(spec.system, spec.seed, drains(spec) if drains and drains(spec) is not None else DRAINS,
                                n_decisions, spec.budget)
        if table_over:
            table = table_over(spec, table)
        table.to_csv(run / "eval_decisions.csv", index=False)
        pd.DataFrame({"episode": [0, 1], "ret": [1.0, 2.0]}).to_csv(run / "eval_episodes.csv", index=False)
        content = summary(spec, **{"model_sha256": hashlib.sha256(model).hexdigest(),
                                   **_fingerprint(run / "eval_decisions.csv", "decisions"),
                                   **_fingerprint(run / "eval_episodes.csv", "episodes"),
                                   **(summary_over(spec) if summary_over else {})})
        (run / "eval_summary.json").write_text(json.dumps(content), encoding="utf-8")
        (run / "summary.json").write_text(json.dumps({"total_steps": content["model_total_steps"], "algo": spec.system,
                                                      "seed": spec.seed}),
                                          encoding="utf-8")


def write_rule(path: Path, **over) -> Path:
    rule = {**RULE, "min_count": 5, "n_boot": 200, **over}  # Behälterkanten wie in der Regel
    path.write_text(yaml.safe_dump(rule), encoding="utf-8")
    return path


def run_script(tmp_path: Path, runs: Path, out: Path, *extra, rule=None, mat=None):
    matrix_file = tmp_path / "matrix.yaml"
    matrix_file.write_text(yaml.safe_dump(mat or matrix()), encoding="utf-8")
    rule_file = rule or write_rule(tmp_path / "rule.yaml")
    command = [sys.executable, str(SCRIPT), "--runs-dir", str(runs), "--matrix", str(matrix_file), "--rule", str(rule_file),
               "--out-dir", str(out), *extra]
    return subprocess.run(command, capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})


def names(path: Path):
    return sorted(p.name for p in path.iterdir())


@pytest.fixture(scope="module")
def ok_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("rq3_ok")
    write_sweep(root / "runs")
    process = run_script(root, root / "runs", root / "out")
    return process, root / "out"


# ---------- Normalfall ----------

def test_a_complete_sweep_writes_the_five_outputs_and_exits_zero(ok_run):
    process, out = ok_run
    assert process.returncode == 0, process.stderr
    assert names(out) == sorted(OUTPUTS + FIGURES)
    for name in FIGURES:
        assert (out / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and (out / name).stat().st_size > 5000


def test_bins_table_has_system_cell_and_the_library_columns_for_every_bin(ok_run):
    _, out = ok_run
    bins = pd.read_csv(out / "rq3_bins.csv")
    assert list(bins.columns)[:7] == ["system", "cell", "bin", "lo", "hi", "n_decisions", "n_runs"]
    assert "clear_goal_mean" in bins.columns and "clear_delta_ci_high" in bins.columns
    assert len(bins) == 2 * 6 and set(bins["cell"]) == {CELL} and set(bins["system"]) == {"hiro_baseline", "chrl"}
    assert bins.groupby("system")["n_decisions"].sum().to_dict() == {"hiro_baseline": 12 * 40 * 5, "chrl": 12 * 40 * 5}
    chrl = bins[bins["system"] == "chrl"].set_index("bin")
    # CHRL: Abstand 2 - b_frac + Rauschen; in [0.75, 1) liegt er zwischen 1 und 1,25, in [1, inf) bei genau 1
    assert 1.0 < chrl.loc["[0.75, 1)", "clear_goal_mean"] <= 1.25 and chrl.loc["[-inf, 0)", "clear_goal_mean"] > 2.0
    assert chrl.loc["[1, inf)", "clear_goal_mean"] == pytest.approx(1.0, abs=1e-3)
    # b_frac = 1: Entscheidung 0 jeder der 12 Episoden und die übrigen 39 der Episode ohne Verbrauch, je Lauf
    assert chrl.loc["[1, inf)", "n_decisions"] == (12 + 39) * 5 and chrl.loc["[1, inf)", "n_runs"] == 5


def test_trends_table_has_one_row_per_run_metric_and_range(ok_run):
    _, out = ok_run
    trends = pd.read_csv(out / "rq3_trends.csv", keep_default_na=False)
    assert list(trends.columns) == ["run_id", "system", "seed", "cell", "metric", "range", "trend", "n_decisions_used",
                                    "n_strata_used", "n_informative", "share_at_one", "nan_reason"]
    assert len(trends) == 10 * 2 * 3
    assert set(zip(trends["metric"], trends["range"])) == {(m, r) for m in ("clear_goal", "clear_delta")
                                                          for r in ("all", "nonnegative", "informative")}
    primary = trends[(trends["metric"] == "clear_delta") & (trends["range"] == "all")].set_index("run_id")
    assert (primary.loc[[f"chrl_{CELL}_s{s}" for s in SEEDS], "trend"].astype(float) < -0.99).all()
    assert (primary.loc[[f"hiro_baseline_{CELL}_s{s}" for s in SEEDS], "trend"].astype(float) > 0.99).all()
    assert (primary["nan_reason"] == "").all() and (primary["n_strata_used"] == 39).all()


def test_the_comparison_has_the_documented_layout_and_signs(ok_run):
    _, out = ok_run
    result = json.loads((out / "rq3_comparison.json").read_text(encoding="utf-8"))
    assert set(result) == {"comparison", "primary", "hypothesis_confirmed", "share_at_one", "share_at_one_basis",
                           "incomplete_runs", "warnings", "rule"}
    assert set(result["comparison"]) == {"clear_goal", "clear_delta"}
    assert set(result["comparison"]["clear_goal"]) == {"all", "nonnegative", "informative"}
    cell = result["comparison"]["clear_goal"]["all"][CELL]
    assert cell["n_pairs"] == 5 and cell["incomplete"] is False and cell["effect"] is True
    assert cell["chrl_mean"] < -0.99 and cell["baseline_mean"] > 0.99 and cell["mean_diff"] == pytest.approx(-2.0, abs=0.02)
    assert cell["ci_high"] < 0 and cell["meets_expected_direction"] is True and cell["hypothesis_confirmed"] is True
    assert result["hypothesis_confirmed"] is True and result["incomplete_runs"] == []
    assert result["rule"]["primary_metric"] == "clear_delta" and result["rule"]["edges"][0] == "-inf"


def test_the_primary_block_is_the_rule_cell_metric_and_range(ok_run):
    _, out = ok_run
    result = json.loads((out / "rq3_comparison.json").read_text(encoding="utf-8"))
    primary = result["primary"]
    assert (primary["metric"], primary["range"], primary["cell"]) == ("clear_delta", "all", CELL)
    assert primary["result"] == result["comparison"]["clear_delta"]["all"][CELL]
    assert primary["verdict"] == primary["result"]["verdict"] == "Effekt in erwarteter Richtung"
    assert primary["effect_interval"] == "t"


def test_stdout_shows_the_verdict_and_both_intervals_next_to_the_primary_result(ok_run):
    process, out = ok_run
    result = json.loads((out / "rq3_comparison.json").read_text(encoding="utf-8"))["primary"]["result"]
    lines = process.stdout.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("RQ3 primär"))
    block = "\n".join(lines[start:start + 6])
    assert "Urteil (t-Intervall): Effekt in erwarteter Richtung" in block
    assert f"t [{result['ci_t_low']:+.3f}, {result['ci_t_high']:+.3f}]" in block
    assert f"Bootstrap [{result['ci_low']:+.3f}, {result['ci_high']:+.3f}]" in block


def test_the_primary_block_follows_another_primary_choice_of_the_rule(tmp_path):
    write_sweep(tmp_path / "runs")
    rule = write_rule(tmp_path / "other.yaml", primary_metric="clear_goal", primary_range="informative")
    process = run_script(tmp_path, tmp_path / "runs", tmp_path / "out", rule=rule)
    assert process.returncode == 0, process.stderr
    result = json.loads((tmp_path / "out" / "rq3_comparison.json").read_text(encoding="utf-8"))
    assert (result["primary"]["metric"], result["primary"]["range"]) == ("clear_goal", "informative")
    assert result["primary"]["result"] == result["comparison"]["clear_goal"]["informative"][CELL]
    assert result["share_at_one_basis"] == {"metric": "clear_goal", "range": "informative"}
    assert "clear_goal" in process.stdout and "informative" in process.stdout


def test_share_at_one_is_the_share_of_decisions_without_cost_in_the_primary_range(ok_run):
    _, out = ok_run
    result = json.loads((out / "rq3_comparison.json").read_text(encoding="utf-8"))
    # 'all': Entscheidungen 1 bis 39 aller 12 Episoden, die Episode mit Verbrauch 0 bleibt bei b_frac 1
    for system in ("hiro_baseline", "chrl"):
        assert result["share_at_one"][system][CELL] == pytest.approx(1 / 12)


def test_the_density_table_counts_every_decision_once_at_the_expected_cells(ok_run):
    _, out = ok_run
    density = pd.read_csv(out / "rq3_density.csv")
    assert list(density.columns) == ["system", "cell", "bin", "ix", "iy", "count"]
    assert density.groupby("system")["count"].sum().to_dict() == {"hiro_baseline": 2400, "chrl": 2400}
    assert len(density) == 2 * 6 * 20 * 20 and density["ix"].max() == 19 and density["iy"].max() == 19
    for system, (ix, iy) in (("chrl", (16, 3)), ("hiro_baseline", (3, 16))):  # dx waagerecht (ix), dy senkrecht (iy)
        part = density[(density["system"] == system) & (density["count"] > 0)]
        assert set(zip(part["ix"], part["iy"])) == {(ix, iy)}
    chrl = density[density["system"] == "chrl"].groupby("bin")["count"].sum()
    bins = pd.read_csv(out / "rq3_bins.csv").query("system == 'chrl'").set_index("bin")["n_decisions"]
    assert chrl.to_dict() == bins.to_dict()  # dieselben Behälter wie in der Behältertabelle


# ---------- Hinweis zur Erwartung ----------

def test_the_not_confirmed_sentence_is_in_the_warnings_and_on_stdout_while_the_rule_says_false(tmp_path):
    write_sweep(tmp_path / "runs")
    rule = write_rule(tmp_path / "unconfirmed.yaml", hypothesis_confirmed=False)
    process = run_script(tmp_path, tmp_path / "runs", tmp_path / "out", rule=rule)
    assert process.returncode == 0, process.stderr
    result = json.loads((tmp_path / "out" / "rq3_comparison.json").read_text(encoding="utf-8"))
    sentences = [w for w in result["warnings"] if NOT_CONFIRMED in w]
    assert result["hypothesis_confirmed"] is False
    assert len(sentences) == 1 and "meets_expected_direction" in sentences[0] and "keine Bestätigung" in sentences[0]
    assert sentences[0] in process.stdout


def test_the_sentence_is_absent_with_the_committed_rule_which_says_confirmed(ok_run):
    process, out = ok_run
    result = json.loads((out / "rq3_comparison.json").read_text(encoding="utf-8"))
    assert result["hypothesis_confirmed"] is True and not any(NOT_CONFIRMED in w for w in result["warnings"])
    assert NOT_CONFIRMED not in process.stdout
    assert result["comparison"]["clear_delta"]["all"][CELL]["hypothesis_confirmed"] is True


def test_stdout_reports_the_primary_verdict_with_the_context_needed_to_read_it(ok_run):
    process, _ = ok_run
    text = process.stdout
    for needle in ("clear_delta", "all", CELL, "CHRL", "Baseline", "n_pairs", "effect", "meets_expected_direction",
                   "share_at_one", "informative"):
        assert needle in text, needle
    assert "Kostenhäufigkeit" in text  # Hinweis: die Differenz kann teils verschiedene Kostenhäufigkeit abbilden
    assert "Läufe: 10 von 10" in text


# ---------- unvollständige Läufe ----------

@pytest.mark.parametrize("damage", ["missing", "corrupt", "mismatch"])
def test_a_run_that_is_not_ok_makes_the_result_incomplete_with_exit_one(tmp_path, damage):
    bad = f"chrl_{CELL}_s3"
    kwargs = {}
    if damage == "missing":
        kwargs["skip"] = (bad,)
    elif damage == "mismatch":
        kwargs["summary_over"] = lambda spec: {"n_episodes": 99} if spec.run_id == bad else {}
    write_sweep(tmp_path / "runs", **kwargs)
    if damage == "corrupt":
        (tmp_path / "runs" / bad / "eval_summary.json").write_text("{kaputt", encoding="utf-8")
    process = run_script(tmp_path, tmp_path / "runs", tmp_path / "out")
    assert process.returncode == 1, process.stderr
    assert bad in process.stdout and damage in process.stdout and "Läufe: 9 von 10" in process.stdout
    result = json.loads((tmp_path / "out" / "rq3_comparison.json").read_text(encoding="utf-8"))
    assert [(r["run_id"], r["status"]) for r in result["incomplete_runs"]] == [(bad, damage)]
    assert result["incomplete_runs"][0]["reason"] and any("unvollständig" in w for w in result["warnings"])
    trends = pd.read_csv(tmp_path / "out" / "rq3_trends.csv")
    assert bad not in set(trends["run_id"]) and len(trends) == 9 * 6
    assert result["primary"]["result"]["n_pairs"] == 4 and result["primary"]["result"]["incomplete"] is True
    # die vier Paare zeigen dieselbe klare Differenz wie vollständig, das Urteil bleibt trotzdem aus
    assert result["primary"]["result"]["ci_t_high"] < 0
    assert result["primary"]["result"]["effect"] is False and result["primary"]["result"]["meets_expected_direction"] is False
    assert result["primary"]["verdict"] == result["primary"]["result"]["verdict"] == "unvollständig"
    assert "Urteil (t-Intervall): unvollständig" in process.stdout


def test_a_main_cell_without_valid_runs_has_the_verdict_unvollstaendig(tmp_path):
    mat = matrix(((25, 1000), (10, 500)))
    skip = {spec.run_id for spec in expand_matrix(mat) if spec.budget == 25}
    write_sweep(tmp_path / "runs", mat=mat, skip=skip)
    process = run_script(tmp_path, tmp_path / "runs", tmp_path / "out", mat=mat)
    assert process.returncode == 1, process.stderr
    primary = json.loads((tmp_path / "out" / "rq3_comparison.json").read_text(encoding="utf-8"))["primary"]
    assert primary["result"] is None and primary["verdict"] == "unvollständig"
    assert "Urteil (t-Intervall): unvollständig" in process.stdout


def test_each_comparison_names_the_expected_pairs_of_the_matrix_and_whether_all_are_there(ok_run, tmp_path):
    _, out = ok_run
    result = json.loads((out / "rq3_comparison.json").read_text(encoding="utf-8"))
    for metric in result["comparison"].values():
        for cells in metric.values():
            cell = cells[CELL]
            assert list(cell)[-2:] == ["n_expected_pairs", "complete"]  # angehängt, die übrigen Schlüssel unverändert
            assert cell["n_expected_pairs"] == len(SEEDS) and cell["complete"] is True
    assert result["primary"]["result"]["complete"] is True
    write_sweep(tmp_path / "runs", skip=(f"chrl_{CELL}_s3",))
    run_script(tmp_path, tmp_path / "runs", tmp_path / "out", "--allow-incomplete")
    partial = json.loads((tmp_path / "out" / "rq3_comparison.json").read_text(encoding="utf-8"))["primary"]["result"]
    assert (partial["n_pairs"], partial["n_expected_pairs"], partial["complete"]) == (len(SEEDS) - 1, len(SEEDS), False)


def test_a_valid_run_without_a_trend_makes_the_comparison_not_complete(tmp_path):
    # chrl_s4 ist gültig, verbraucht aber nie Budget: kein Trend (NaN), der Seed fällt aus den Paaren
    write_sweep(tmp_path / "runs", drains=lambda spec: [0.0] * 12 if spec.run_id == f"chrl_{CELL}_s4" else None)
    run_script(tmp_path, tmp_path / "runs", tmp_path / "out", "--allow-incomplete")
    result = json.loads((tmp_path / "out" / "rq3_comparison.json").read_text(encoding="utf-8"))
    assert result["incomplete_runs"] == []  # kein Lauf ungültig, trotzdem fehlt ein Paar gegenüber der Matrix
    primary = result["primary"]["result"]
    assert (primary["n_pairs"], primary["n_expected_pairs"], primary["complete"]) == (len(SEEDS) - 1, len(SEEDS), False)
    assert primary["n_chrl"] == len(SEEDS) - 1 and primary["n_baseline"] == len(SEEDS)


def test_allow_incomplete_turns_exit_one_into_zero_but_keeps_the_listing(tmp_path):
    write_sweep(tmp_path / "runs", skip=(f"chrl_{CELL}_s3",))
    process = run_script(tmp_path, tmp_path / "runs", tmp_path / "out", "--allow-incomplete")
    assert process.returncode == 0, process.stderr
    assert f"chrl_{CELL}_s3" in process.stdout
    assert (tmp_path / "out" / "rq3_comparison.json").is_file()


def test_a_run_without_a_decisions_file_is_corrupt_and_listed_not_a_silent_drop(tmp_path):
    write_sweep(tmp_path / "runs")
    (tmp_path / "runs" / f"chrl_{CELL}_s1" / "eval_decisions.csv").unlink()
    process = run_script(tmp_path, tmp_path / "runs", tmp_path / "out")
    assert process.returncode == 1, process.stderr
    assert f"chrl_{CELL}_s1: corrupt" in process.stdout and "eval_decisions.csv fehlt" in process.stdout
    result = json.loads((tmp_path / "out" / "rq3_comparison.json").read_text(encoding="utf-8"))
    assert [(r["run_id"], r["status"]) for r in result["incomplete_runs"]] == [(f"chrl_{CELL}_s1", "corrupt")]


# ---------- Abbruch ----------

def test_an_inconsistent_goal_scale_in_a_cell_aborts_and_removes_old_outputs(tmp_path):
    write_sweep(tmp_path / "runs")
    out = tmp_path / "out"
    assert run_script(tmp_path, tmp_path / "runs", out).returncode == 0
    (out / "other.txt").write_text("bleibt", encoding="utf-8")
    write_sweep(tmp_path / "runs", summary_over=lambda spec: {"goal_scale": 0.5} if spec.run_id == f"chrl_{CELL}_s2" else {})
    # Regel ohne festen goal_scale, sonst wäre nur dieser eine Lauf ein mismatch (festgelegter Wert 0,75) und die übrigen blieben ok
    uniform = tmp_path / "sweep_uniform.yaml"
    sweep_rule = yaml.safe_load((REPO / "configs" / "sweep_analysis.yaml").read_text(encoding="utf-8"))
    uniform.write_text(yaml.safe_dump({**sweep_rule, "goal_scale": None}), encoding="utf-8")
    process = run_script(tmp_path, tmp_path / "runs", out, "--sweep-rule", str(uniform))
    # load_sweep macht alle Läufe zu mismatch (goal_scale nicht einheitlich), kein gültiger Lauf bleibt: Abbruch
    assert process.returncode == 2
    assert "Traceback" in process.stderr and "goal_scale nicht einheitlich" in process.stdout
    assert names(out) == ["other.txt"]


def test_a_decisions_table_that_fails_the_library_checks_aborts_without_outputs(tmp_path):
    def poison(spec, table):
        if spec.run_id == f"hiro_baseline_{CELL}_s0":
            table.loc[5, "clear_goal"] = math.nan
        return table

    write_sweep(tmp_path / "runs", table_over=poison)
    process = run_script(tmp_path, tmp_path / "runs", tmp_path / "out")
    assert process.returncode == 2 and "Traceback" in process.stderr and "clear_goal" in process.stderr
    assert not (tmp_path / "out").exists() or names(tmp_path / "out") == []


def test_a_goal_outside_the_square_aborts(tmp_path):
    def poison(spec, table):
        if spec.run_id == f"chrl_{CELL}_s0":
            table.loc[3, "goal_dx"] = 9.0
        return table

    write_sweep(tmp_path / "runs", table_over=poison)
    process = run_script(tmp_path, tmp_path / "runs", tmp_path / "out")
    assert process.returncode == 2 and "extent" in process.stderr


def test_a_missing_runs_directory_aborts(tmp_path):
    process = run_script(tmp_path, tmp_path / "gibt_es_nicht", tmp_path / "out")
    assert process.returncode == 2 and "Traceback" in process.stderr


def test_a_main_cell_that_is_not_in_the_matrix_aborts_before_any_computation(tmp_path):
    write_sweep(tmp_path / "runs")
    out = tmp_path / "out"
    rule = write_rule(tmp_path / "bad_cell.yaml", main_cell={"budget": 99, "episode_len": 1000})
    process = run_script(tmp_path, tmp_path / "runs", out, "--allow-incomplete", rule=rule)
    assert process.returncode == 2 and "Traceback" in process.stderr
    assert "main_cell" in process.stderr and "nicht in der Matrix" in process.stderr
    assert "Läufe:" not in process.stdout
    assert not out.exists() or names(out) == []


def test_a_primary_choice_that_is_not_in_the_rule_aborts(tmp_path):
    write_sweep(tmp_path / "runs")
    rule = write_rule(tmp_path / "bad.yaml", primary_range="gibt_es_nicht")
    process = run_script(tmp_path, tmp_path / "runs", tmp_path / "out", rule=rule)
    assert process.returncode == 2 and "primary_range" in process.stderr
    assert not (tmp_path / "out").exists() or names(tmp_path / "out") == []


# ---------- NaN-Trends mit Grund ----------

def test_nan_trends_carry_the_reason_and_are_counted_on_stdout(tmp_path):
    # chrl_s2: nur zwei Episoden mit Verbrauch -> 78 Entscheidungen mit b_frac < 1, weniger als min_informative = 100
    # chrl_s4: nie Verbrauch -> in keinem Abschnitt drei verschiedene b_frac -> keine brauchbare Schicht
    drains = {f"chrl_{CELL}_s2": [0.0] * 10 + [0.5, 1.0], f"chrl_{CELL}_s4": [0.0] * 12}
    write_sweep(tmp_path / "runs", drains=lambda spec: drains.get(spec.run_id))
    rule = write_rule(tmp_path / "rule100.yaml", min_informative=100)
    process = run_script(tmp_path, tmp_path / "runs", tmp_path / "out", rule=rule)
    # alle Läufe gültig, aber das primäre Urteil beruht auf 3 statt 5 Paaren: unvollständig, Exit-Code 1
    assert process.returncode == 1, process.stderr
    assert run_script(tmp_path, tmp_path / "runs", tmp_path / "out2", "--allow-incomplete", rule=rule).returncode == 0
    trends = pd.read_csv(tmp_path / "out" / "rq3_trends.csv", keep_default_na=False)
    row = lambda run, metric="clear_goal", rng="all": trends[(trends["run_id"] == f"chrl_{CELL}_{run}") & (trends["metric"] == metric)
                                                              & (trends["range"] == rng)].iloc[0]
    few = row("s2")
    assert few["trend"] == "" and few["nan_reason"] == "zu wenige informative Entscheidungen"
    assert few["n_informative"] == 78 and few["n_strata_used"] == 39
    none = row("s4")
    assert none["trend"] == "" and none["nan_reason"] == "keine brauchbare Schicht"
    assert none["n_strata_used"] == 0 and none["n_decisions_used"] == 0 and none["share_at_one"] == ""
    assert row("s0")["nan_reason"] == "" and row("s0")["trend"] != ""
    assert (trends["nan_reason"] != "").sum() >= 4
    assert set(trends.loc[trends["trend"] == "", "nan_reason"]) <= {"zu wenige informative Entscheidungen", "keine brauchbare Schicht"}
    assert (trends.loc[trends["trend"] != "", "nan_reason"] == "").all()
    assert "keine brauchbare Schicht" in process.stdout and "zu wenige informative Entscheidungen" in process.stdout
    result = json.loads((tmp_path / "out" / "rq3_comparison.json").read_text(encoding="utf-8"))
    assert result["primary"]["result"]["n_pairs"] == 3 and result["primary"]["result"]["incomplete"] is True
    assert result["primary"]["result"]["n_chrl"] == 3
    assert any("clear_delta" in w and "Trend" in w for w in result["warnings"])


# ---------- Maskierung der Abbildungen ----------

def _load_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("analyze_rq3_script", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)  # ohne __main__: main() läuft nicht
    return script


def test_the_density_figure_gets_validity_and_run_counts_from_the_bins_table(tmp_path, monkeypatch):
    # min_count 50: der Behälter [-inf, 0) hat je System nur 45 Entscheidungen (9 je Lauf) und wird maskiert
    write_sweep(tmp_path / "runs")
    matrix_file = tmp_path / "matrix.yaml"
    matrix_file.write_text(yaml.safe_dump(matrix()), encoding="utf-8")
    script = _load_script()
    calls = []
    real = script.plot_density
    monkeypatch.setattr(script, "plot_density", lambda *args, **kwargs: calls.append(kwargs) or real(*args, **kwargs))
    args = argparse.Namespace(runs_dir=tmp_path / "runs", matrix=matrix_file, sweep_rule=REPO / "configs" / "sweep_analysis.yaml",
                              rule=write_rule(tmp_path / "rule.yaml", min_count=50), out_dir=tmp_path / "out",
                              allow_incomplete=False)
    assert script.analyze(args) == 0
    assert len(calls) == 1
    bins = pd.read_csv(tmp_path / "out" / "rq3_bins.csv")
    expected_valid = np.stack([bins.loc[bins["system"] == s, "clear_goal_mean"].notna().to_numpy() for s in ("hiro_baseline", "chrl")])
    expected_runs = np.stack([bins.loc[bins["system"] == s, "n_runs"].to_numpy() for s in ("hiro_baseline", "chrl")])
    assert calls[0]["valid"].dtype == bool and np.array_equal(calls[0]["valid"], expected_valid)
    assert np.array_equal(calls[0]["n_runs"], expected_runs)
    assert not calls[0]["valid"][:, 0].any() and calls[0]["valid"][:, 1:].all()  # nur der Behälter [-inf, 0) ist zu klein
    assert (bins.loc[bins["bin"] == "[-inf, 0)", "n_decisions"] == 45).all()


# ---------- mehrere Zellen ----------

def test_every_cell_gets_its_own_rows_and_figures(tmp_path):
    mat = matrix(((25, 1000), (10, 500)))
    write_sweep(tmp_path / "runs", mat=mat)
    process = run_script(tmp_path, tmp_path / "runs", tmp_path / "out", mat=mat)
    assert process.returncode == 0, process.stderr
    out = tmp_path / "out"
    assert names(out) == sorted(OUTPUTS + FIGURES + ["rq3_clearance_B10_T500.png", "rq3_density_B10_T500.png"])
    assert set(pd.read_csv(out / "rq3_bins.csv")["cell"]) == {CELL, "B10_T500"}
    result = json.loads((out / "rq3_comparison.json").read_text(encoding="utf-8"))
    assert set(result["comparison"]["clear_goal"]["all"]) == {CELL, "B10_T500"}
    assert result["primary"]["cell"] == CELL
