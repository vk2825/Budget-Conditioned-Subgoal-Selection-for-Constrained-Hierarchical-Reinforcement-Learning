import numpy as np
import pandas as pd
import pytest

from chrl.analysis.validation_curves import (compare_curves, is_systematic, load_curves, onset_epoch,
                                              summarize_differences)

EPOCHS = 20


def _write_run(root, name, cost, multiplier=None, crlf=False):
    run = root / name
    run.mkdir(parents=True)
    frame = pd.DataFrame({
        "Train/Epoch": np.arange(len(cost)), "Metrics/EpCost": cost, "Metrics/EpRet": np.asarray(cost) * 0.5,
        "Metrics/LagrangeMultiplier": multiplier if multiplier is not None else np.zeros(len(cost)),
    })
    text = frame.to_csv(index=False)
    (run / "progress.csv").write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))


def _group(root, prefix, offset, n=5, seed=0, noise=1.0):
    rng = np.random.default_rng(seed)
    for i in range(n):
        _write_run(root, f"{prefix}_B25_T1000_s{i}", offset + rng.normal(0, noise, EPOCHS))
    return root


def test_curves_have_one_column_per_run_and_one_row_per_epoch(tmp_path):
    _group(tmp_path, "run", 20.0, n=3)
    curves = load_curves([tmp_path], "Metrics/EpCost")
    assert curves.shape == (EPOCHS, 3) and list(curves.columns) == sorted(curves.columns)
    assert curves.index.tolist() == list(range(EPOCHS))


def test_progress_files_with_windows_line_endings_are_read(tmp_path):
    _write_run(tmp_path, "a_s0", np.arange(5, dtype=float), crlf=True)
    assert load_curves([tmp_path], "Metrics/EpCost")["a_s0"].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_runs_from_several_folders_are_combined(tmp_path):
    _group(tmp_path / "a", "x", 20.0, n=2)
    _group(tmp_path / "b", "y", 20.0, n=3)
    assert load_curves([tmp_path / "a", tmp_path / "b"], "Metrics/EpCost").shape == (EPOCHS, 5)


def test_a_missing_column_runs_of_different_length_or_nan_are_errors(tmp_path):
    _group(tmp_path / "ok", "x", 20.0, n=2)
    with pytest.raises(ValueError, match="Spalte"):
        load_curves([tmp_path / "ok"], "Metrics/Gibt/Es/Nicht")
    _write_run(tmp_path / "ok", "short_s9", np.zeros(EPOCHS - 3))
    with pytest.raises(ValueError, match="Epochen"):
        load_curves([tmp_path / "ok"], "Metrics/EpCost")
    _write_run(tmp_path / "nan", "n_s0", np.array([1.0, np.nan, 3.0]))
    with pytest.raises(ValueError, match="nicht endlich"):
        load_curves([tmp_path / "nan"], "Metrics/EpCost")


def test_an_empty_folder_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="keine Läufe"):
        load_curves([tmp_path], "Metrics/EpCost")


def test_identical_groups_are_rarely_separated():
    rng = np.random.default_rng(1)
    own = pd.DataFrame(rng.normal(20, 1, (EPOCHS, 10)))
    ref = pd.DataFrame(rng.normal(20, 1, (EPOCHS, 10)))
    table = compare_curves(own, ref, n_boot=500, seed=0)
    assert list(table.columns) == ["epoch", "own_mean", "ref_mean", "diff", "ci_low", "ci_high", "separated"]
    assert table["separated"].sum() <= 3 and len(table) == EPOCHS


def test_a_clear_shift_is_separated_in_every_epoch_with_the_right_sign():
    rng = np.random.default_rng(2)
    own = pd.DataFrame(rng.normal(30, 1, (EPOCHS, 6)))
    ref = pd.DataFrame(rng.normal(20, 1, (EPOCHS, 6)))
    table = compare_curves(own, ref, n_boot=500, seed=0)
    assert table["separated"].all() and (table["diff"] > 5).all() and (table["ci_low"] > 0).all()


def test_the_comparison_is_reproducible_and_needs_equal_epoch_counts():
    rng = np.random.default_rng(3)
    own, ref = pd.DataFrame(rng.normal(0, 1, (EPOCHS, 4))), pd.DataFrame(rng.normal(0, 1, (EPOCHS, 3)))
    pd.testing.assert_frame_equal(compare_curves(own, ref, 200, 0), compare_curves(own, ref, 200, 0))
    with pytest.raises(ValueError, match="Epochen"):
        compare_curves(own, ref.iloc[:-1], 200, 0)


def test_summary_counts_the_longest_run_of_separated_epochs_with_the_same_sign():
    separated = [False, True, True, True, False, True, True, False, False, True]
    diff = [0.0, 1.0, 2.0, 1.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0]
    table = pd.DataFrame({"epoch": range(10), "separated": separated, "diff": diff, "own_mean": 1.0, "ref_mean": 1.0,
                          "ci_low": 0.0, "ci_high": 0.0})
    summary = summarize_differences(table)
    assert summary["n_separated"] == 6 and summary["longest_run"] == 3 and summary["longest_run_start"] == 1
    assert summary["longest_run_sign"] == 1 and summary["mean_diff"] == pytest.approx(0.5)


def test_summary_without_separated_epochs_has_no_run():
    table = pd.DataFrame({"epoch": range(3), "separated": [False] * 3, "diff": [0.1, -0.1, 0.0], "own_mean": 1.0,
                          "ref_mean": 1.0, "ci_low": -1.0, "ci_high": 1.0})
    summary = summarize_differences(table)
    assert summary["n_separated"] == 0 and summary["longest_run"] == 0 and summary["longest_run_start"] is None


def test_a_difference_counts_as_systematic_only_from_ten_separated_epochs_in_a_row():
    assert is_systematic({"longest_run": 10}) and not is_systematic({"longest_run": 9})
    assert is_systematic({"longest_run": 4}, min_run=4) and not is_systematic({"longest_run": 0})


def test_onset_epoch_is_the_first_epoch_with_a_positive_mean_multiplier():
    curves = pd.DataFrame({"a": [0, 0, 0, 0.02, 0.06], "b": [0, 0, 0, 0.02, 0.06]})
    assert onset_epoch(curves) == 3
    assert onset_epoch(pd.DataFrame({"a": [0.0, 0.0]})) is None


def _run_script(tmp_path, own_dirs, ref_dirs):
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "compare_validation_curves.py"
    process = subprocess.run(
        [sys.executable, str(script), "--own-dir", *map(str, own_dirs), "--ref-dir", *map(str, ref_dirs),
         "--out-dir", str(tmp_path / "out"), "--n-boot", "300", "--min-run", "8"],
        capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    report = tmp_path / "out" / "validation_curves.json"
    return process, (json.loads(report.read_text(encoding="utf-8")) if report.exists() else None)


def _runs_with(root, prefix, cost, multiplier, n=5, seed=0):
    rng = np.random.default_rng(seed)
    for i in range(n):
        _write_run(root, f"{prefix}_s{i}", cost + rng.normal(0, 1, EPOCHS), multiplier + rng.normal(0, 0.01, EPOCHS))


def test_script_exit_codes_for_equal_shifted_and_broken_groups(tmp_path):
    _runs_with(tmp_path / "own", "own", 20.0, 0.3, seed=1)
    _runs_with(tmp_path / "ref", "ref", 20.0, 0.3, seed=2)
    process, report = _run_script(tmp_path, [tmp_path / "own"], [tmp_path / "ref"])
    assert process.returncode == 0, process.stdout + process.stderr
    assert report["Metrics/EpCost"]["n_own"] == 5 and report["min_run"] == 8
    _runs_with(tmp_path / "shifted", "own", 30.0, 0.3, seed=3)
    process, report = _run_script(tmp_path, [tmp_path / "shifted"], [tmp_path / "ref"])
    assert process.returncode == 1 and report["Metrics/EpCost"]["systematic"] is True
    process, _ = _run_script(tmp_path, [tmp_path / "gibt_es_nicht"], [tmp_path / "ref"])
    assert process.returncode == 2
