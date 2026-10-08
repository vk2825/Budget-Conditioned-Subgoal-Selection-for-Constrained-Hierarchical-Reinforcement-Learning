import numpy as np
import pandas as pd
import pytest

from chrl.launch.matrix import RunSpec
from chrl.omni.runner import build_omnisafe_cfgs, pilot_fingerprint, summarize_progress, warmup_epochs_for

CFG = {
    "device": "cpu",
    "torch_threads": 1,
    "wandb": {"enabled": False, "entity": "vk2825", "project": "bachelor"},
}


def _spec(system="PPOLag", seed=3, budget=25.0):
    return RunSpec(f"{system}_B25_T1000_s{seed}", system, budget, 1000, seed)


def test_cfgs_use_cpu_one_thread_and_budget(tmp_path):
    cfgs = build_omnisafe_cfgs(_spec(budget=40.0), CFG, tmp_path, 1_000_000)
    assert cfgs["seed"] == 3
    assert cfgs["train_cfgs"]["device"] == "cpu"
    assert cfgs["train_cfgs"]["torch_threads"] == 1
    assert cfgs["train_cfgs"]["total_steps"] == 1_000_000
    assert cfgs["lagrange_cfgs"]["cost_limit"] == 40.0
    assert cfgs["logger_cfgs"]["log_dir"] == str(tmp_path)


def test_algo_overrides_are_applied_and_defaults_untouched(tmp_path):
    over = {"steps_per_epoch": 1000, "start_learning_steps": 500}
    cfgs = build_omnisafe_cfgs(_spec("SACLag"), CFG, tmp_path, 3000, algo_overrides=over)
    assert cfgs["algo_cfgs"] == over
    default = build_omnisafe_cfgs(_spec("SACLag"), CFG, tmp_path, 3000)
    assert "algo_cfgs" not in default


def test_wandb_flag_follows_config(tmp_path):
    on = {**CFG, "wandb": {"enabled": True, "entity": "vk2825", "project": "bachelor"}}
    assert build_omnisafe_cfgs(_spec(), on, tmp_path, 10)["logger_cfgs"]["use_wandb"] is True
    assert build_omnisafe_cfgs(_spec(), CFG, tmp_path, 10)["logger_cfgs"]["use_wandb"] is False


def test_warmup_keeps_omnisafe_default_steps():
    # OmniSafe: 100 Epochen à 2000 Schritte. Bei größeren Epochen muss der Warm-up gleich viele Schritte dauern.
    assert warmup_epochs_for("SACLag", 2000) == 100
    assert warmup_epochs_for("SACLag", 20_000) == 10
    assert warmup_epochs_for("SACPID", 20_000) == 10
    assert warmup_epochs_for("TD3Lag", 20_000) == 10


def test_on_policy_has_no_warmup():
    assert warmup_epochs_for("PPOLag", 20_000) is None
    assert warmup_epochs_for("CPPOPID", 20_000) is None


def test_warmup_is_at_least_one_epoch():
    assert warmup_epochs_for("SACLag", 1_000_000) == 1


def test_fingerprint_unchanged_for_on_policy_and_includes_warmup_for_off_policy():
    ppo = RunSpec("PPOLag_B25_T1000_s0", "PPOLag", 25.0, 1000, 0)
    sac = RunSpec("SACLag_B25_T1000_s0", "SACLag", 25.0, 1000, 0)
    # Format der bereits fertigen PPOLag-Läufe, die nicht neu laufen sollen
    assert pilot_fingerprint(ppo, 1_000_000, 20_000) == "steps=1000000;epoch=20000;budget=25;T=1000"
    assert pilot_fingerprint(sac, 1_000_000, 20_000) == "steps=1000000;epoch=20000;budget=25;T=1000;warmup=10"


def test_lambda_lr_override_lands_in_lagrange_cfgs(tmp_path):
    cfgs = build_omnisafe_cfgs(_spec("SACLag", budget=25.0), CFG, tmp_path, 3000, lagrange_overrides={"lambda_lr": 2e-6})
    assert cfgs["lagrange_cfgs"] == {"cost_limit": 25.0, "lambda_lr": 2e-6}
    default = build_omnisafe_cfgs(_spec("SACLag", budget=25.0), CFG, tmp_path, 3000)
    assert default["lagrange_cfgs"] == {"cost_limit": 25.0}


def test_fingerprint_includes_lambda_lr_only_when_set():
    sac = RunSpec("SACLag_B25_T1000_s0", "SACLag", 25.0, 1000, 0)
    base = "steps=1000000;epoch=20000;budget=25;T=1000;warmup=10"
    assert pilot_fingerprint(sac, 1_000_000, 20_000, lambda_lr=None) == base
    assert pilot_fingerprint(sac, 1_000_000, 20_000, lambda_lr=2e-6) == base + ";lambda_lr=2e-06"


def _write_progress(tmp_path, ret, cost, mult):
    n = len(ret)
    df = pd.DataFrame(
        {
            "Metrics/EpRet": ret,
            "Metrics/EpCost": cost,
            "Metrics/LagrangeMultiplier": mult,
            "TotalEnvSteps": np.arange(1, n + 1) * 1000.0,
            "Time/Total": np.arange(1, n + 1) * 10.0,
        }
    )
    csv = tmp_path / "progress.csv"
    df.to_csv(csv, index=False)
    return csv


def test_summary_from_synthetic_csv(tmp_path):
    csv = _write_progress(
        tmp_path,
        ret=list(np.arange(10, dtype=float)),
        cost=[30.0] * 8 + [20.0, 24.0],
        mult=[0.1] * 8 + [0.2, 0.4],
    )
    s = summarize_progress(csv, budget=25.0)
    assert s["final_return"] == 8.5
    assert s["final_cost"] == 22.0
    assert s["cost_std_last_fifth"] == pytest.approx(np.std([20.0, 24.0], ddof=1))
    assert s["multiplier_mean_last_fifth"] == pytest.approx(0.3)
    assert s["multiplier_std_last_fifth"] == pytest.approx(np.std([0.2, 0.4], ddof=1))
    assert s["steps_per_s"] == 100.0
    assert s["wall_s"] == 100.0
    assert s["total_steps"] == 10000


def test_summary_skips_nan_rows(tmp_path):
    csv = _write_progress(
        tmp_path,
        ret=[np.nan, np.nan] + [float(x) for x in range(1, 9)],
        cost=[np.nan, np.nan] + [10.0] * 8,
        mult=[0.1] * 10,
    )
    s = summarize_progress(csv, budget=25.0)
    assert s["final_return"] == 7.5
    assert s["final_cost"] == 10.0
