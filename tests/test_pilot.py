import json

import numpy as np
import pandas as pd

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
    """algos: Name -> dict(cost=[...], std=[...], ret=[...], wall=[...]) mit je 5 Werten."""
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
                    "multiplier_std_last_fifth": 0.1,
                    "wall_s": d.get("wall", [1000.0] * 5)[seed],
                }
            )
    return pd.DataFrame(rows)


def test_only_one_algo_feasible_wins():
    df = make_df(SACLag=dict(cost=[20] * 5), PPOLag=dict(cost=[20, 20, 20, 40, 40]))
    out = decide(df, RULE)
    assert out["winner"] == "SACLag"
    assert out["needs_pid"] is False


def test_crashed_seed_counts_as_infeasible():
    ok = make_df(PPOLag=dict(cost=[20, 20, 20, 20, NAN]), SACLag=dict(cost=[20, 20, 40, 40, 40]))
    assert decide(ok, RULE)["winner"] == "PPOLag"
    too_few = make_df(PPOLag=dict(cost=[20, 20, 20, NAN, NAN]), SACLag=dict(cost=[20, 20, 40, 40, 40]))
    assert decide(too_few, RULE)["needs_pid"] is True


def test_none_feasible_flags_pid():
    df = make_df(PPOLag=dict(cost=[40] * 5), SACLag=dict(cost=[40] * 5))
    out = decide(df, RULE)
    assert out["needs_pid"] is True
    assert out["winner"] in {"PPOLag", "SACLag"}


def test_stability_decides():
    df = make_df(PPOLag=dict(cost=[20] * 5, std=[1.0] * 5), SACLag=dict(cost=[20] * 5, std=[3.0] * 5))
    assert decide(df, RULE)["winner"] == "PPOLag"


def test_performance_decides_when_stability_equal():
    df = make_df(
        PPOLag=dict(cost=[20] * 5, ret=[100, 101, 99, 100, 100]),
        SACLag=dict(cost=[20] * 5, ret=[50, 51, 49, 50, 50]),
    )
    assert decide(df, RULE)["winner"] == "PPOLag"


def test_wallclock_decides_when_returns_overlap():
    df = make_df(PPOLag=dict(cost=[20] * 5, wall=[1000] * 5), SACLag=dict(cost=[20] * 5, wall=[4000] * 5))
    assert decide(df, RULE)["winner"] == "PPOLag"


def test_tie_goes_to_tie_break():
    df = make_df(PPOLag=dict(cost=[20] * 5), SACLag=dict(cost=[20] * 5))
    assert decide(df, RULE)["winner"] == "SACLag"


def test_missing_summary_gives_nan_row_with_algo_and_seed(tmp_path):
    run = tmp_path / "PPOLag_B25_T1000_s0"
    run.mkdir()
    summary = {"algo": "PPOLag", "seed": 0, "final_cost": 20.0, "final_return": 5.0,
               "cost_std_last_fifth": 1.0, "multiplier_std_last_fifth": 0.1, "wall_s": 10.0}
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    df = load_pilot_summaries(tmp_path, ["PPOLag_B25_T1000_s0", "PPOLag_B25_T1000_s1"])
    assert len(df) == 2
    missing = df[df["seed"] == 1].iloc[0]
    assert missing["algo"] == "PPOLag"
    assert np.isnan(missing["final_cost"])
