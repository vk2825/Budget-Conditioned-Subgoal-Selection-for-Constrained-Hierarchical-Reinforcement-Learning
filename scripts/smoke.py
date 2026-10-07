"""Schneller Gesamtcheck vor einem Sweep: Umgebung, Simulator-Zugriff, Launcher und OmniSafe-Runner."""
import torch  # noqa: F401  # unter Windows vor pandas & Co. laden (sonst WinError 1114)
import sys
import tempfile
from pathlib import Path

import numpy as np

from chrl.envs.factory import make_env
from chrl.envs.sim_access import get_hazards
from chrl.launch.launcher import run_all
from chrl.launch.matrix import RunSpec

REPO = Path(__file__).resolve().parents[1]


def check_env() -> None:
    env = make_env(episode_len=200, budget=25.0)
    _, info = env.reset(seed=0)
    assert "pose" in info and "budget_remaining" in info
    for _ in range(200):
        obs, _, _, terminated, truncated, info = env.step(env.action_space.sample())
        assert np.isfinite(obs).all() and np.isfinite(info["budget_remaining"])
        if terminated or truncated:
            break
    centers, radius = get_hazards(env)
    assert len(centers) > 0 and radius > 0


def check_launcher(tmp: Path) -> None:
    runs = [RunSpec(f"smoke{i}", "x", 25.0, 1000, i) for i in range(2)]
    result = run_all(
        runs, lambda spec, run_dir: [sys.executable, "-c", "print('ok')"], tmp / "launcher",
        max_parallel=2, poll_s=0.05,
    )
    assert set(result.values()) == {"done"}, result


def check_omnisafe(tmp: Path) -> None:
    runs = [RunSpec("smoke_PPOLag", "PPOLag", 25.0, 1000, 0), RunSpec("smoke_SACLag", "SACLag", 25.0, 1000, 0)]

    def command_for(spec, run_dir):
        cmd = [
            sys.executable, str(REPO / "scripts" / "run_omnisafe.py"),
            "--algo", spec.system, "--seed", "0", "--steps", "2000", "--budget", "25",
            "--steps-per-epoch", "1000", "--run-dir", str(run_dir),
        ]
        if spec.system.startswith("SAC"):
            cmd += ["--start-learning-steps", "500"]
        return cmd

    result = run_all(runs, command_for, tmp / "omni", max_parallel=2)
    assert set(result.values()) == {"done"}, result
    for run in runs:
        assert (tmp / "omni" / run.run_id / "summary.json").exists(), run.run_id


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        for name, check in (
            ("Umgebung und Simulator-Zugriff", check_env),
            ("Launcher", lambda: check_launcher(tmp)),
            ("OmniSafe-Runner (PPOLag, SACLag)", lambda: check_omnisafe(tmp)),
        ):
            try:
                check()
            except Exception as error:  # jede Abweichung bricht den Smoke-Test ab
                print(f"FAIL {name}: {error!r}")
                sys.exit(1)
            print(f"ok   {name}")
    print("SMOKE OK")


if __name__ == "__main__":
    main()
