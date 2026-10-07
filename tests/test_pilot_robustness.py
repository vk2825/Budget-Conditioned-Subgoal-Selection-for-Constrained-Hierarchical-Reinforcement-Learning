import json

import pandas as pd
import pytest

from chrl.analysis.pilot import decide, load_pilot_summaries

NAN = float("nan")
RULE = {
    "budget": 25.0,
    "cost_tolerance": 2.5,
    "min_seeds_feasible": 4,
    "stability_rel_margin": 0.2,
    "wallclock_rel_margin": 0.5,
    "tie_break": "SACLag",
}


def make_df(**algos):
    rows = []
    for algo, d in algos.items():
        for seed in range(5):
            rows.append(
                {
                    "run_id": f"{algo}_B25_T1000_s{seed}",
                    "algo": algo,
                    "seed": seed,
                    "final_cost": d["cost"][seed],
                    "cost_std_last_fifth": d.get("std", [2.0] * 5)[seed],
                    "final_return": d.get("ret", [50.0] * 5)[seed],
                    "multiplier_mean_last_fifth": d.get("mult_mean", [0.1] * 5)[seed],
                    "multiplier_std_last_fifth": d.get("mult_std", [0.01] * 5)[seed],
                    "wall_s": d.get("wall", [1000.0] * 5)[seed],
                }
            )
    return pd.DataFrame(rows)


def test_incomplete_flag_and_warning_reason():
    df = make_df(PPOLag=dict(cost=[20, 20, 20, 20, NAN]), SACLag=dict(cost=[20] * 5))
    out = decide(df, RULE)
    assert out["incomplete"] is True
    assert any("ohne gültige Daten" in reason for reason in out["reasons"])


def test_complete_data_is_not_incomplete():
    df = make_df(PPOLag=dict(cost=[20] * 5), SACLag=dict(cost=[20] * 5))
    assert decide(df, RULE)["incomplete"] is False


def test_algo_without_valid_runs_raises():
    df = make_df(PPOLag=dict(cost=[NAN] * 5), SACLag=dict(cost=[20] * 5))
    with pytest.raises(ValueError):
        decide(df, RULE)


def test_nan_stability_is_skipped_with_reason():
    df = make_df(PPOLag=dict(cost=[20] * 5, std=[NAN] * 5), SACLag=dict(cost=[20] * 5, std=[3.0] * 5))
    out = decide(df, RULE)
    assert any("Stabilität" in reason and "nicht vergleichbar" in reason for reason in out["reasons"])


def test_multiplier_oscillation_in_both_flags_pid():
    rule = {**RULE, "pid_cv_threshold": 0.5}
    wild = dict(cost=[20] * 5, mult_mean=[0.1] * 5, mult_std=[0.2] * 5)
    assert decide(make_df(PPOLag=wild, SACLag=wild), rule)["needs_pid"] is True


def test_oscillation_in_only_one_does_not_flag_pid():
    rule = {**RULE, "pid_cv_threshold": 0.5}
    wild = dict(cost=[20] * 5, mult_mean=[0.1] * 5, mult_std=[0.2] * 5)
    calm = dict(cost=[20] * 5, mult_mean=[0.1] * 5, mult_std=[0.01] * 5)
    assert decide(make_df(PPOLag=wild, SACLag=calm), rule)["needs_pid"] is False


def _write_summary(runs_dir, run_id, **overrides):
    summary = {
        "algo": run_id.split("_")[0], "seed": int(run_id.rsplit("_s", 1)[1]), "budget": 25.0,
        "total_steps": 1000, "final_return": 5.0, "final_cost": 20.0, "cost_std_last_fifth": 1.0,
        "multiplier_mean_last_fifth": 0.1, "multiplier_std_last_fifth": 0.01, "wall_s": 10.0,
        **overrides,
    }
    (runs_dir / run_id).mkdir()
    (runs_dir / run_id / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def test_loader_marks_status_per_run(tmp_path):
    _write_summary(tmp_path, "PPOLag_B25_T1000_s0")
    (tmp_path / "PPOLag_B25_T1000_s1").mkdir()
    (tmp_path / "PPOLag_B25_T1000_s1" / "summary.json").write_text("{kaputt", encoding="utf-8")
    _write_summary(tmp_path, "PPOLag_B25_T1000_s2", total_steps=500)
    _write_summary(tmp_path, "PPOLag_B25_T1000_s3", budget=10.0)
    ids = [f"PPOLag_B25_T1000_s{i}" for i in range(5)]  # s4 fehlt ganz
    df = load_pilot_summaries(tmp_path, ids, expected_steps=1000, expected_budget=25.0)
    assert dict(zip(df["run_id"], df["status"])) == {
        ids[0]: "ok", ids[1]: "corrupt", ids[2]: "mismatch", ids[3]: "mismatch", ids[4]: "missing",
    }
    assert df.loc[df["run_id"] == ids[2], "final_cost"].isna().all()
    assert df.loc[df["run_id"] == ids[0], "final_cost"].iloc[0] == 20.0
