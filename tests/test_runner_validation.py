import numpy as np
import pandas as pd

from chrl.omni.runner import summarize_progress, validate_summary

GOOD = {
    "final_return": 1.0,
    "final_cost": 2.0,
    "cost_std_last_fifth": 0.1,
    "multiplier_mean_last_fifth": 0.1,
    "multiplier_std_last_fifth": 0.0,
    "steps_per_s": 100.0,
    "wall_s": 10.0,
    "total_steps": 1000,
}


def _write_csv(tmp_path, rows, time_total=None):
    df = pd.DataFrame(
        {
            "Metrics/EpRet": np.arange(rows, dtype=float),
            "Metrics/EpCost": np.arange(rows, dtype=float) + 10,
            "Metrics/LagrangeMultiplier": np.linspace(0.1, 0.2, rows),
            "TotalEnvSteps": np.arange(1, rows + 1) * 1000.0,
            "Time/Total": time_total if time_total is not None else np.arange(1, rows + 1) * 10.0,
        }
    )
    path = tmp_path / "progress.csv"
    df.to_csv(path, index=False)
    return path


def test_short_run_still_has_finite_std(tmp_path):
    summary = summarize_progress(_write_csv(tmp_path, 3), budget=25.0)
    assert np.isfinite(summary["cost_std_last_fifth"])
    assert np.isfinite(summary["multiplier_std_last_fifth"])


def test_valid_summary_has_no_problems():
    assert validate_summary(GOOD, expected_steps=1000) == []


def test_nan_and_inf_are_reported():
    assert validate_summary({**GOOD, "final_cost": float("nan")}, 1000)
    assert validate_summary({**GOOD, "steps_per_s": float("inf")}, 1000)


def test_too_few_steps_is_reported():
    assert validate_summary({**GOOD, "total_steps": 500}, 1000)


def test_zero_wall_time_is_reported(tmp_path):
    csv = _write_csv(tmp_path, 4, time_total=[0.0, 0.0, 0.0, 0.0])
    summary = summarize_progress(csv, budget=25.0)
    assert validate_summary(summary, expected_steps=1000)


def test_nonfinite_final_overshoot_is_reported_but_a_missing_one_is_fine():
    assert validate_summary(GOOD, 1000) == []
    assert validate_summary({**GOOD, "final_overshoot": 1.5}, 1000) == []
    assert validate_summary({**GOOD, "final_overshoot": float("nan")}, 1000)


def test_final_overshoot_only_when_the_column_exists(tmp_path):
    csv = _write_csv(tmp_path, 10)
    assert "final_overshoot" not in summarize_progress(csv, budget=25.0)
    df = pd.read_csv(csv)
    df["Metrics/EpOvershoot"] = np.arange(10, dtype=float)
    df.to_csv(csv, index=False)
    summary = summarize_progress(csv, budget=25.0)
    assert summary["final_overshoot"] == 8.5  # Mittel des letzten Fuenftels (zwei Zeilen: 8 und 9)
