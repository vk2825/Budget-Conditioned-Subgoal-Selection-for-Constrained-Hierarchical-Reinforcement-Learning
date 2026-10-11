import os
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import chrl.analysis.curves as curves_module  # noqa: E402
from chrl.analysis.curves import cell_bands, curve_band, load_group_curves, plot_cell  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "plot_curves.py"
EPOCHS = 12
STEPS = (np.arange(EPOCHS) + 1) * 20_000
RET, COST, MULT = "Metrics/EpRet", "Metrics/EpCost", "Metrics/LagrangeMultiplier"
MATRIX = {"systems": ["hiro_baseline", "chrl"],
          "cells": [{"budget": 25, "episode_len": 1000}, {"budget": 10, "episode_len": 500}], "seeds": [0, 1, 2]}


# ---------- Hilfen ----------

def _write_progress(runs_dir: Path, run_id: str, steps=STEPS, offset=0.0, crlf=False, drop=None, values=None):
    run = runs_dir / run_id
    run.mkdir(parents=True, exist_ok=True)
    n = len(steps)
    frame = pd.DataFrame({
        "TotalEnvSteps": steps, "Train/Epoch": np.arange(n), RET: offset + np.arange(n, dtype=float),
        COST: 20.0 + offset + np.arange(n, dtype=float), MULT: 0.1 * np.arange(n, dtype=float),
    })
    if values is not None:
        for column, array in values.items():
            frame[column] = array
    if drop:
        frame = frame.drop(columns=drop)
    text = frame.to_csv(index=False)
    (run / "progress.csv").write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))


def _write_cell(runs_dir: Path, budget=25, episode_len=1000, skip=(), systems=("hiro_baseline", "chrl"), seeds=(0, 1, 2),
                **over):
    for system in systems:
        for seed in seeds:
            run_id = f"{system}_B{budget:g}_T{episode_len}_s{seed}"
            if run_id not in skip:
                _write_progress(runs_dir, run_id, offset=seed + (5.0 if system == "chrl" else 0.0), **over)


def _bands(runs_dir: Path, budget=25, episode_len=1000, columns=(RET, COST, MULT), n_boot=200):
    return cell_bands(runs_dir, MATRIX, budget, episode_len, columns, n_boot, 0)


# ---------- curve_band ----------

def test_band_contains_the_mean_and_is_reproducible():
    rng = np.random.default_rng(1)
    curves = pd.DataFrame(rng.normal(20.0, 3.0, size=(EPOCHS, 5)))
    band = curve_band(curves, n_boot=2000, seed=3)
    assert list(band.columns) == ["epoch", "mean", "ci_low", "ci_high", "n_runs"]
    assert band["epoch"].tolist() == list(range(EPOCHS)) and (band["n_runs"] == 5).all()
    np.testing.assert_allclose(band["mean"], curves.mean(axis=1))
    assert ((band["ci_low"] <= band["mean"]) & (band["mean"] <= band["ci_high"])).all()
    assert (band["ci_high"] > band["ci_low"]).all()
    pd.testing.assert_frame_equal(band, curve_band(curves, n_boot=2000, seed=3))
    assert not band["ci_low"].equals(curve_band(curves, n_boot=2000, seed=4)["ci_low"])


def test_band_of_identical_runs_has_no_width():
    curves = pd.DataFrame(np.tile(np.arange(EPOCHS, dtype=float)[:, None], (1, 4)))
    band = curve_band(curves, n_boot=500)
    np.testing.assert_allclose(band["ci_low"], band["mean"])
    np.testing.assert_allclose(band["ci_high"], band["mean"])


def test_band_resamples_the_same_runs_in_every_epoch():
    # Jeder Lauf ist ein fester Versatz plus Epoche: bei gleichen Indizes in allen Epochen ist die Bandbreite konstant.
    offsets = np.array([0.0, 3.0, 10.0, 11.0, 30.0])
    curves = pd.DataFrame(offsets[None, :] + np.arange(EPOCHS, dtype=float)[:, None])
    band = curve_band(curves, n_boot=1000)
    width = (band["ci_high"] - band["ci_low"]).to_numpy()
    np.testing.assert_allclose(width, width[0], atol=1e-9)
    assert width[0] > 0


def _unchunked_band(curves: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Referenz ohne Zerlegung: alle Ziehungen auf einmal, gleiche Indexmatrix wie `curve_band`."""
    values = curves.to_numpy(dtype=float)
    idx = np.random.default_rng(seed).integers(0, values.shape[1], size=(n_boot, values.shape[1]))
    low, high = np.percentile(values[:, idx].mean(axis=2), [2.5, 97.5], axis=1)
    return pd.DataFrame({"epoch": np.arange(len(values)), "mean": values.mean(axis=1), "ci_low": low, "ci_high": high,
                         "n_runs": values.shape[1]})


def test_band_of_a_chunked_bootstrap_equals_an_unchunked_reference(monkeypatch):
    curves = pd.DataFrame(np.random.default_rng(2).normal(size=(EPOCHS, 4)))
    n_boot = 52  # nicht durch die Blockgröße 7 teilbar: der letzte Block ist kürzer (3 Ziehungen)
    reference = _unchunked_band(curves, n_boot, seed=1)
    default = curve_band(curves, n_boot=n_boot, seed=1)  # ein einziger Block
    monkeypatch.setattr(curves_module, "_CHUNK", 7)
    chunked = curve_band(curves, n_boot=n_boot, seed=1)
    pd.testing.assert_frame_equal(default, reference)
    pd.testing.assert_frame_equal(chunked, reference)


def test_band_without_runs_or_with_bad_input_is_an_error():
    with pytest.raises(ValueError, match="Läufe"):
        curve_band(pd.DataFrame(index=range(EPOCHS)))
    with pytest.raises(ValueError, match="n_boot"):
        curve_band(pd.DataFrame(np.ones((3, 2))), n_boot=0)


# ---------- load_group_curves ----------

def test_group_curves_return_the_step_axis_and_one_column_per_existing_run(tmp_path):
    _write_progress(tmp_path, "a_s0", offset=0.0, crlf=True)
    _write_progress(tmp_path, "a_s1", offset=1.0)
    steps, curves = load_group_curves(tmp_path, ["a_s0", "a_s1", "a_s2"], RET)
    np.testing.assert_array_equal(steps, STEPS)
    assert list(curves.columns) == ["a_s0", "a_s1"] and curves.shape == (EPOCHS, 2)
    assert curves["a_s1"].iloc[0] == 1.0


def test_group_without_any_run_is_empty(tmp_path):
    steps, curves = load_group_curves(tmp_path, ["a_s0"], RET)
    assert len(steps) == 0 and curves.shape[1] == 0


def test_runs_with_different_epoch_counts_are_an_error(tmp_path):
    _write_progress(tmp_path, "a_s0")
    _write_progress(tmp_path, "a_s1", steps=STEPS[:-2])
    with pytest.raises(ValueError, match="Epochen"):
        load_group_curves(tmp_path, ["a_s0", "a_s1"], RET)


def test_runs_with_the_same_length_but_another_step_axis_are_an_error(tmp_path):
    _write_progress(tmp_path, "a_s0")
    _write_progress(tmp_path, "a_s1", steps=STEPS * 2)
    with pytest.raises(ValueError, match="Schritt"):
        load_group_curves(tmp_path, ["a_s0", "a_s1"], RET)


def test_a_missing_column_or_non_finite_values_are_errors(tmp_path):
    _write_progress(tmp_path, "a_s0", drop=[MULT])
    with pytest.raises(ValueError, match="Spalte"):
        load_group_curves(tmp_path, ["a_s0"], MULT)
    _write_progress(tmp_path, "b_s0", values={RET: [np.nan] + [1.0] * (EPOCHS - 1)})
    with pytest.raises(ValueError, match="endlich"):
        load_group_curves(tmp_path, ["b_s0"], RET)
    _write_progress(tmp_path, "c_s0", drop=["TotalEnvSteps"])
    with pytest.raises(ValueError, match="TotalEnvSteps"):
        load_group_curves(tmp_path, ["c_s0"], RET)


def test_a_progress_file_without_rows_is_an_error(tmp_path):
    _write_progress(tmp_path, "a_s0", steps=np.array([], dtype=int))
    with pytest.raises(ValueError, match="Epochen"):
        load_group_curves(tmp_path, ["a_s0"], RET)


# ---------- cell_bands ----------

def test_cell_bands_are_in_long_format_for_both_systems(tmp_path):
    _write_cell(tmp_path)
    bands = _bands(tmp_path)
    assert list(bands.columns) == ["system", "column", "step", "mean", "ci_low", "ci_high", "n_runs"]
    assert len(bands) == 2 * 3 * EPOCHS
    chosen = bands[(bands["system"] == "chrl") & (bands["column"] == RET)]
    np.testing.assert_array_equal(chosen["step"], STEPS)
    assert chosen["mean"].iloc[0] == pytest.approx(5.0 + 1.0)  # Versatz 5 (CHRL) plus mittlerer Seed-Versatz 1
    assert (bands["n_runs"] == 3).all()


def test_both_systems_share_the_step_axis(tmp_path):
    _write_cell(tmp_path, systems=("hiro_baseline",))
    _write_cell(tmp_path, systems=("chrl",), steps=STEPS + 20_000)
    with pytest.raises(ValueError, match="Schritt"):
        _bands(tmp_path)


def test_both_systems_with_a_different_epoch_count_are_an_error(tmp_path):
    _write_cell(tmp_path, systems=("hiro_baseline",))
    _write_cell(tmp_path, systems=("chrl",), steps=STEPS[:-1])
    with pytest.raises(ValueError, match="Schritt"):
        _bands(tmp_path)


def test_a_missing_run_is_reported_and_the_existing_runs_are_used(tmp_path):
    _write_cell(tmp_path, skip=("chrl_B25_T1000_s2",))
    with pytest.warns(UserWarning, match="chrl_B25_T1000_s2"):
        bands = _bands(tmp_path)
    counts = bands.groupby("system")["n_runs"].unique()
    assert counts["chrl"].tolist() == [2] and counts["hiro_baseline"].tolist() == [3]


def test_a_system_without_runs_is_left_out(tmp_path):
    _write_cell(tmp_path, systems=("hiro_baseline",))
    with pytest.warns(UserWarning, match="chrl"):
        bands = _bands(tmp_path)
    assert set(bands["system"]) == {"hiro_baseline"} and len(bands) == 3 * EPOCHS


def test_a_cell_without_any_run_is_empty(tmp_path):
    _write_cell(tmp_path, budget=10, episode_len=500)
    with pytest.warns(UserWarning, match="B = 25"):
        bands = _bands(tmp_path, budget=25, episode_len=1000)
    assert bands.empty and list(bands.columns) == ["system", "column", "step", "mean", "ci_low", "ci_high", "n_runs"]


def test_a_cell_that_is_not_in_the_matrix_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="Zelle"):
        _bands(tmp_path, budget=99, episode_len=1000)


def test_a_broken_run_in_a_cell_is_an_error(tmp_path):
    _write_cell(tmp_path)
    _write_progress(tmp_path, "chrl_B25_T1000_s1", steps=STEPS[:-3], offset=6.0)
    with pytest.raises(ValueError, match="Epochen"):
        _bands(tmp_path)


# ---------- plot_cell ----------

def _line_ys(ax):
    return [np.asarray(line.get_ydata(), dtype=float) for line in ax.get_lines()]


def test_plot_has_three_panels_with_the_budget_line_in_the_cost_panel(tmp_path):
    _write_cell(tmp_path)
    fig = plot_cell(_bands(tmp_path), budget=25.0, episode_len=1000)
    try:
        ret_ax, cost_ax, mult_ax = fig.axes
        assert len(fig.axes) == 3
        assert "B = 25" in fig._suptitle.get_text() and "T = 1000" in fig._suptitle.get_text()
        budget_lines = [ys for ys in _line_ys(cost_ax) if len(ys) == 2 and np.all(ys == 25.0)]
        assert len(budget_lines) == 1
        assert not any(len(ys) == 2 and np.all(ys == 25.0) for ys in _line_ys(ret_ax) + _line_ys(mult_ax))
        assert ret_ax.get_ylabel() and cost_ax.get_ylabel() and mult_ax.get_ylabel() and mult_ax.get_xlabel()
    finally:
        plt.close(fig)


def test_plot_uses_fixed_colours_and_shows_the_run_count_in_the_legend(tmp_path):
    _write_cell(tmp_path, skip=("chrl_B25_T1000_s2",))
    with pytest.warns(UserWarning):
        bands = _bands(tmp_path)
    fig = plot_cell(bands, budget=25.0, episode_len=1000)
    try:
        legend = fig.axes[0].get_legend()
        assert legend is not None
        assert [t.get_text() for t in legend.get_texts()] == ["Baseline (n = 3)", "CHRL (n = 2)"]
        colours = {}
        for line in fig.axes[0].get_lines():
            colours[line.get_label()] = matplotlib.colors.to_hex(line.get_color()).lower()
        assert colours["Baseline (n = 3)"] == "#0072b2" and colours["CHRL (n = 2)"] == "#d55e00"
        for ax in fig.axes:  # Band als fill_between, Mittel als Linie
            assert len(ax.collections) == 2
    finally:
        plt.close(fig)


def test_plot_keeps_the_colours_when_one_system_is_missing(tmp_path):
    _write_cell(tmp_path, systems=("chrl",))
    with pytest.warns(UserWarning):
        bands = _bands(tmp_path)
    fig = plot_cell(bands, budget=25.0, episode_len=1000)
    try:
        legend = fig.axes[0].get_legend()
        assert [t.get_text() for t in legend.get_texts()] == ["CHRL (n = 3)"]
        main = [line for line in fig.axes[0].get_lines() if line.get_label().startswith("CHRL")]
        assert matplotlib.colors.to_hex(main[0].get_color()).lower() == "#d55e00"
    finally:
        plt.close(fig)


def test_plot_of_empty_bands_is_an_error():
    empty = pd.DataFrame(columns=["system", "column", "step", "mean", "ci_low", "ci_high", "n_runs"])
    with pytest.raises(ValueError, match="Bänder"):
        plot_cell(empty, budget=25.0, episode_len=1000)


# ---------- Skript ----------

def _run_script(runs_dir: Path, out_dir: Path, matrix: dict = MATRIX, extra=()):
    matrix_file = out_dir.parent / "matrix.yaml"
    matrix_file.write_text(yaml.safe_dump(matrix), encoding="utf-8")
    command = [sys.executable, str(SCRIPT), "--runs-dir", str(runs_dir), "--matrix", str(matrix_file),
               "--out-dir", str(out_dir), "--n-boot", "100", *extra]
    return subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "PYTHONUTF8": "1"})


def test_the_script_writes_one_png_per_cell_and_the_bands_csv(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "out"
    _write_cell(runs, 25, 1000)
    _write_cell(runs, 10, 500)
    process = _run_script(runs, out)
    assert process.returncode == 0, process.stderr
    for name in ("curves_B25_T1000.png", "curves_B10_T500.png"):
        assert (out / name).stat().st_size > 1000
        assert (out / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    table = pd.read_csv(out / "curves_bands.csv")
    assert list(table.columns) == ["budget", "episode_len", "system", "column", "step", "mean", "ci_low", "ci_high",
                                   "n_runs"]
    assert len(table) == 2 * 2 * 3 * EPOCHS
    assert set(zip(table["budget"], table["episode_len"])) == {(25.0, 1000), (10.0, 500)}


def test_the_script_with_missing_runs_warns_and_exits_zero(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "out"
    _write_cell(runs, 25, 1000, skip=("chrl_B25_T1000_s0",))
    process = _run_script(runs, out)  # Zelle B10/T500 hat gar keine Läufe
    assert process.returncode == 0, process.stderr
    assert "chrl_B25_T1000_s0" in process.stderr and "B = 10" in process.stderr
    assert (out / "curves_B25_T1000.png").is_file() and not (out / "curves_B10_T500.png").exists()
    assert set(pd.read_csv(out / "curves_bands.csv")["budget"]) == {25.0}


def test_the_script_removes_old_outputs_and_leaves_no_partial_output_after_an_abort(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "out"
    _write_cell(runs, 25, 1000)
    _write_cell(runs, 10, 500)
    assert _run_script(runs, out).returncode == 0
    (out / "other.txt").write_text("bleibt", encoding="utf-8")
    _write_progress(runs, "hiro_baseline_B10_T500_s1", steps=STEPS[:-2])  # kaputter Lauf in der zweiten Zelle
    process = _run_script(runs, out)
    assert process.returncode == 2
    assert "Traceback" in process.stderr and "Epochen" in process.stderr
    assert sorted(path.name for path in out.iterdir()) == ["other.txt"]


def test_the_script_aborts_with_two_when_the_runs_directory_does_not_exist(tmp_path):
    process = _run_script(tmp_path / "gibt_es_nicht", tmp_path / "out")
    assert process.returncode == 2 and "Traceback" in process.stderr
    assert not (tmp_path / "out" / "curves_bands.csv").exists()


def test_the_script_aborts_when_no_run_exists_in_any_cell(tmp_path):
    (tmp_path / "runs").mkdir()
    process = _run_script(tmp_path / "runs", tmp_path / "out")
    assert process.returncode == 2 and "Traceback" in process.stderr
    assert not (tmp_path / "out" / "curves_bands.csv").exists()
